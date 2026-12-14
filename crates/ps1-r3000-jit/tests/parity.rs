//! Cycle-exact and bit-exact parity tests comparing `R3000Jit` against the pure-Rust
//! `ps1-r3000` interpreter across the full MIPS I ISA, load/branch delay slots, exceptions,
//! GTE (COP2), DMA/SMC invalidation, hardware IRQs, and savestate roundtrips.
#![forbid(unsafe_code)]

use ps1_r3000_jit::R3000Jit;
use ps1emu_core::{EXPANDED_RAM_BYTES, PowerOn, Region, System};

fn write_ram_words(sys: &mut System, addr: u32, words: &[u32]) {
    let mask = sys.ram_mask() & !3;
    let ram = sys.ram_mut();
    for (i, &w) in words.iter().enumerate() {
        let off = ((addr.wrapping_add((i as u32) * 4)) & mask) as usize;
        ram[off..off + 4].copy_from_slice(&w.to_le_bytes());
    }
}

fn setup_pair(entry_pc: u32, handler: &[u32], prog_addr: u32, prog: &[u32]) -> (System, System) {
    let mut interp = System::new(Region::Ntsc, PowerOn::default());
    let mut jit = System::new(Region::Ntsc, PowerOn::default());

    for sys in [&mut interp, &mut jit] {
        write_ram_words(sys, 0x0080, handler);
        write_ram_words(sys, prog_addr, prog);
        // Kernel mode, COP2 usable, BEV=0 (RAM vector 0x8000_0080), IM2+IEc enabled.
        sys.cpu.cop0.sr = 0x4000_0401;
        // Enable 4 KiB L1 I-cache.
        sys.cpu.icache.control = 0x0001_E988;
        sys.cpu.set_pc(entry_pc);
    }

    if ps1_r3000_jit::is_supported() {
        let runner = R3000Jit::new().expect("x86_64 Unix JIT initializes");
        jit.set_cpu_runner(Some(Box::new(runner)));
    }
    (interp, jit)
}

fn assert_systems_bit_exact(interp: &mut System, jit: &mut System, label: &str) {
    assert_eq!(interp.cpu.regs, jit.cpu.regs, "{label}: GPR mismatch");
    assert_eq!(interp.cpu.pc, jit.cpu.pc, "{label}: PC mismatch");
    assert_eq!(interp.cpu.next_pc, jit.cpu.next_pc, "{label}: next_pc mismatch");
    assert_eq!(interp.cpu.in_delay_slot, jit.cpu.in_delay_slot, "{label}: in_delay_slot mismatch");
    assert_eq!(interp.cpu.branch_taken, jit.cpu.branch_taken, "{label}: branch_taken mismatch");
    assert_eq!(interp.cpu.load_delay, jit.cpu.load_delay, "{label}: load_delay mismatch");
    assert_eq!(interp.cpu.hi, jit.cpu.hi, "{label}: HI mismatch");
    assert_eq!(interp.cpu.lo, jit.cpu.lo, "{label}: LO mismatch");
    assert_eq!(
        interp.cpu.mult_div_ready_cycle, jit.cpu.mult_div_ready_cycle,
        "{label}: mult_div_ready_cycle mismatch"
    );
    assert_eq!(interp.cpu.cycles, jit.cpu.cycles, "{label}: cycle count mismatch");
    assert_eq!(interp.cpu.cop0.sr, jit.cpu.cop0.sr, "{label}: COP0 SR mismatch");
    assert_eq!(interp.cpu.cop0.cause, jit.cpu.cop0.cause, "{label}: COP0 Cause mismatch");
    assert_eq!(interp.cpu.cop0.epc, jit.cpu.cop0.epc, "{label}: COP0 EPC mismatch");
    assert_eq!(interp.cpu.cop0.tar, jit.cpu.cop0.tar, "{label}: COP0 TAR mismatch");
    assert_eq!(
        interp.cpu.cop0.bad_vaddr, jit.cpu.cop0.bad_vaddr,
        "{label}: COP0 BadVAddr mismatch"
    );
    assert_eq!(interp.ram(), jit.ram(), "{label}: Main RAM mismatch");
    assert_eq!(interp.bus.scratchpad, jit.bus.scratchpad, "{label}: Scratchpad mismatch");
    assert_eq!(interp.save_state(), jit.save_state(), "{label}: full savestate mismatch");
}

/// Minimal RAM exception handler at `0x8000_0080`: increments `$k0` (`$26`) at `[0x8000_0060]`
/// counter, clears Timer2/VBlank IRQ if ExcCode==0, otherwise advances EPC past the faulting
/// instruction (or past branch+delay when `Cause.BD` is set), and returns via `RFE`.
fn standard_exception_handler() -> Vec<u32> {
    vec![
        0x401A_6800, // mfc0  $k0, Cause
        0x401B_7000, // mfc0  $k1, EPC
        0x335A_007C, // andi  $k0, $k0, 0x7C
        0x1340_0007, // beq   $k0, $0, irq_path (+7)
        0x0000_0000, // nop
        // Fault path: if Cause.BD (bit 31) is set, advance EPC by 8, else by 4.
        0x401A_6800, // mfc0  $k0, Cause
        0x0000_0000, // nop (load delay)
        0x0740_0002, // bltz  $k0, bd_skip (+2)
        0x277B_0004, // addiu $k1, $k1, 4 (delay slot)
        0x1000_0001, // b     ret_fault (+1)
        0x0000_0000, // nop
        // bd_skip:
        0x277B_0004, // addiu $k1, $k1, 4 (total +8)
        // ret_fault:
        0x0360_0008, // jr    $k1
        0x4200_0010, // rfe
        // irq_path: ack all I_STAT bits and return to EPC.
        0x3C1A_1F80, // lui   $k0, 0x1F80
        0xAF40_1070, // sw    $0, 0x1070($k0)
        0x0360_0008, // jr    $k1
        0x4200_0010, // rfe
    ]
}

#[test]
fn jit_matches_interpreter_across_all_mips_opcodes_and_exceptions() {
    let prog: &[u32] = &[
        // ALU immediates + $0 folding
        0x3C01_1234, // lui   $1, 0x1234
        0x3421_5678, // ori   $1, $1, 0x5678
        0x2402_FFFC, // addiu $2, $0, -4
        0x2400_1234, // addiu $0, $0, 0x1234
        0x3023_0FF0, // andi  $3, $1, 0x0FF0
        0x3824_AAAA, // xori  $4, $1, 0xAAAA
        0x2845_0000, // slti  $5, $2, 0
        0x2C46_0001, // sltiu $6, $2, 1
        // R-type ALU + shifts
        0x0022_3821, // addu  $7, $1, $2
        0x00E1_4023, // subu  $8, $7, $1
        0x0023_4824, // and   $9, $1, $3
        0x0024_5025, // or    $10, $1, $4
        0x0024_5826, // xor   $11, $1, $4
        0x0024_6027, // nor   $12, $1, $4
        0x0041_682A, // slt   $13, $2, $1
        0x0041_702B, // sltu  $14, $2, $1
        0x0001_7900, // sll   $15, $1, 4
        0x0001_8102, // srl   $16, $1, 4
        0x0002_8903, // sra   $17, $2, 4
        0x00A1_9004, // sllv  $18, $1, $5
        0x00A1_9806, // srlv  $19, $1, $5
        0x00A2_A007, // srav  $20, $2, $5
        // MULT / MULTU / DIV / DIVU + stalls + edge cases
        0x0022_0018, // mult  $1, $2
        0x0000_0010, // mfhi  $0 (must still stall!)
        0x0000_A810, // mfhi  $21
        0x0000_B012, // mflo  $22
        0x0023_0019, // multu $1, $3
        0x0000_B812, // mflo  $23
        0x0023_001A, // div   $1, $3
        0x0000_C010, // mfhi  $24
        0x0000_C812, // mflo  $25
        0x0020_001A, // div   $1, $0 (pos / 0)
        0x0000_C010, // mfhi  $24
        0x0000_C812, // mflo  $25
        0x0040_001A, // div   $2, $0 (neg / 0)
        0x0000_C010, // mfhi  $24
        0x0000_C812, // mflo  $25
        0x3C0E_8000, // lui   $14, 0x8000 (i32::MIN)
        0x240F_FFFF, // addiu $15, $0, -1
        0x01CF_001A, // div   $14, $15 (i32::MIN / -1)
        0x0000_C010, // mfhi  $24
        0x0000_C812, // mflo  $25
        0x0020_001B, // divu  $1, $0
        0x0000_C010, // mfhi  $24
        0x0000_C812, // mflo  $25
        // Main RAM + Scratchpad + KSEG1 stores & loads + LWL/LWR/SWL/SWR + load delay
        0x3C1C_8000, // lui   $gp, 0x8000
        0xAF81_1000, // sw    $1, 0x1000($gp)
        0xA781_1004, // sh    $1, 0x1004($gp)
        0xA381_1006, // sb    $1, 0x1006($gp)
        0xAB81_1009, // swl   $1, 0x1009($gp)
        0xBB81_1006, // swr   $1, 0x1006($gp)
        0x8F87_1000, // lw    $7, 0x1000($gp)
        0x00E0_4021, // addu  $8, $7, $0 (load-delay hazard: must see OLD $7!)
        0x8789_1004, // lh    $9, 0x1004($gp)
        0x978A_1004, // lhu   $10, 0x1004($gp)
        0x838B_1006, // lb    $11, 0x1006($gp)
        0x938C_1006, // lbu   $12, 0x1006($gp)
        0x8B8D_1009, // lwl   $13, 0x1009($gp)
        0x9B8D_1006, // lwr   $13, 0x1006($gp) (merges into pending $13!)
        0x0000_0000, // nop
        // Scratchpad accesses
        0x3C1D_1F80, // lui   $sp, 0x1F80
        0xAFA1_0010, // sw    $1, 0x10($sp)
        0xA7A1_0014, // sh    $1, 0x14($sp)
        0xA3A1_0016, // sb    $1, 0x16($sp)
        0x8FA3_0010, // lw    $3, 0x10($sp)
        0x87A4_0014, // lh    $4, 0x14($sp)
        0x83A5_0016, // lb    $5, 0x16($sp)
        0x0000_0000, // nop
        // KSEG1 uncached RAM access
        0x3C10_A000, // lui   $s0, 0xA000
        0xAE01_1040, // sw    $1, 0x1040($s0)
        0x8E11_1040, // lw    $s1, 0x1040($s0)
        0x0000_0000, // nop
        // COP2 (GTE) transfers, LWC2/SWC2, and RTPS command
        0x4881_0000, // mtc2  $1, $0
        0x48C2_0800, // ctc2  $2, $1
        0x4A18_0001, // cop2  RTPS
        0x4804_0000, // mfc2  $4, $0
        0x4845_0800, // cfc2  $5, $1
        0xCB81_1000, // lwc2  $1, 0x1000($gp)
        0xEB81_1020, // swc2  $1, 0x1020($gp)
        // Signed overflow trap (ADD / ADDI / SUB) + misaligned LW/SW trap + SYSCALL
        0x3C12_7FFF, // lui   $s2, 0x7FFF
        0x3652_FFFF, // ori   $s2, $s2, 0xFFFF (i32::MAX)
        0x2253_0001, // addi  $s3, $s2, 1 (overflow -> traps!)
        0x0252_9820, // add   $s3, $s2, $s2 (overflow -> traps!)
        0x8F86_1001, // lw    $6, 0x1001($gp) (AdEL -> traps!)
        0xAF86_1002, // sw    $6, 0x1002($gp) (AdES -> traps!)
        0x0000_000C, // syscall (traps!)
        // Branches, links, delay-slot load, and tight loop
        0x2414_0010, // addiu $s4, $0, 16
        // loop:
        0x2694_FFFF, // addiu $s4, $s4, -1
        0x1680_FFFE, // bne   $s4, $0, loop (-2)
        0x8F95_1000, // lw    $s5, 0x1000($gp) (load in branch delay slot!)
        // Spin forever
        0x1000_FFFF, // beq   $0, $0, -1
        0x0000_0000, // nop
    ];

    let (mut interp, mut jit) =
        setup_pair(0x8000_0200, &standard_exception_handler(), 0x0200, prog);

    // Run in several chunks of different sizes so near-limit boundary crossing is stressed.
    for chunk in [17, 53, 120, 400, 1000, 2500] {
        interp.run_cycles(chunk);
        jit.run_cycles(chunk);
        assert_systems_bit_exact(&mut interp, &mut jit, &format!("after chunk {chunk}"));
    }
}

#[test]
fn jit_handles_self_modifying_code_and_dma_overwrites_identically_to_interpreter() {
    // Program writes a new `addiu $2, $0, 0x77` instruction to `0x8000_0300` (different cache line),
    // jumps there, then triggers DMA6 OTC over a previously executed page and verifies exact parity.
    let prog: &[u32] = &[
        0x3C08_8000, // lui   $t0, 0x8000
        0x3C09_2402, // lui   $t1, 0x2402
        0x3529_0011, // ori   $t1, $t1, 0x0011  (`addiu $2, $0, 0x11`)
        0xAD09_0400, // sw    $t1, 0x0400($t0)
        0x3C0A_03E0, // lui   $t2, 0x03E0
        0x354A_0008, // ori   $t2, $t2, 0x0008  (`jr $ra`)
        0xAD0A_0404, // sw    $t2, 0x0404($t0)
        0xAD00_0408, // sw    $0,  0x0408($t0)  (`nop`)
        // Call 0x8000_0400 -> $2 = 0x11 (now compiled in page 0 AND resident in L1 line 0x40!)
        0x0C00_0100, // jal   0x8000_0400
        0x0000_0000, // nop
        0x0040_8021, // addu  $s0, $2, $0  ($s0 = 0x11)
        // Overwrite 0x8000_0400 with `addiu $2, $0, 0x77` WITHOUT flushing I-cache!
        0x3C09_2402, // lui   $t1, 0x2402
        0x3529_0077, // ori   $t1, $t1, 0x0077
        0xAD09_0400, // sw    $t1, 0x0400($t0)
        // Call 0x8000_0400 again -> L1 cache still holds `0x11` (hardware stale L1 behavior)!
        0x0C00_0100, // jal   0x8000_0400
        0x0000_0000, // nop
        0x0040_8821, // addu  $s1, $2, $0  (must still be 0x11, matching hardware L1!)
        // Now write to 0x8000_2400 (which aliases the SAME L1 I-cache line 0x40 after 4 KiB!)
        // and execute it to evict 0x8000_0400 from L1 I-cache!
        0xAD0A_2400, // sw    $t2, 0x2400($t0)  (`jr $ra` at 0x8000_2400)
        0xAD00_2404, // sw    $0,  0x2404($t0)  (`nop`)
        0x0C00_0900, // jal   0x8000_2400       (evicts L1 line 0x40!)
        0x0000_0000, // nop
        // Call 0x8000_0400 a third time -> MUST refill from RAM and execute `0x77`!
        0x0C00_0100, // jal   0x8000_0400
        0x0000_0000, // nop
        0x0040_9021, // addu  $s2, $2, $0  (must be 0x77!)
        // Trigger DMA6 OTC over 0x8000_2400..0x8000_240C to test DMA page invalidation.
        0x3C0B_1F80, // lui   $t3, 0x1F80
        0x3C0C_0800, // lui   $t4, 0x0800
        0xAD6C_10F0, // sw    $t4, 0x10F0($t3)  (DPCR enable DMA6)
        0x240C_240C, // addiu $t4, $0, 0x240C
        0xAD6C_10E0, // sw    $t4, 0x10E0($t3)  (D6_MADR)
        0x240C_0004, // addiu $t4, $0, 4
        0xAD6C_10E4, // sw    $t4, 0x10E4($t3)  (D6_BCR)
        0x3C0C_1100, // lui   $t4, 0x1100
        0x358C_0002, // ori   $t4, $t4, 0x0002
        0xAD6C_10E8, // sw    $t4, 0x10E8($t3)  (D6_CHCR trigger)
        // Done: spin
        0x1000_FFFF, // beq   $0, $0, -1
        0x0000_0000, // nop
    ];

    let (mut interp, mut jit) =
        setup_pair(0x8000_0200, &standard_exception_handler(), 0x0200, prog);
    interp.run_cycles(2000);
    jit.run_cycles(2000);

    assert_eq!(interp.cpu.regs[16], 0x11);
    assert_eq!(interp.cpu.regs[17], 0x11);
    assert_eq!(interp.cpu.regs[18], 0x77);
    assert_systems_bit_exact(&mut interp, &mut jit, "SMC + L1 eviction + DMA6");
}

#[test]
fn jit_matches_interpreter_with_timer_irqs_and_savestate_roundtrip() {
    // Tight compute loop running while Timer2 fires periodic IRQ6 interrupts.
    let prog: &[u32] = &[
        0x3C08_1F80, // lui   $t0, 0x1F80
        0x2409_0040, // addiu $t1, $0, 0x40     (IRQ6 Timer2 mask)
        0xAD09_1074, // sw    $t1, 0x1074($t0)  (I_MASK = Timer2)
        0x2409_00C8, // addiu $t1, $0, 200      (target = 200 cycles)
        0xAD09_1128, // sw    $t1, 0x1128($t0)  (T2 target)
        0x2409_0058, // addiu $t1, $0, 0x58     (ZRET | CMP_IRQ | REPEAT)
        0xAD09_1124, // sw    $t1, 0x1124($t0)  (T2 mode)
        0x2410_0000, // addiu $s0, $0, 0
        0x2411_0001, // addiu $s1, $0, 1
        // loop:
        0x0211_8021, // addu  $s0, $s0, $s1
        0x2631_0003, // addiu $s1, $s1, 3
        0x1000_FFFD, // beq   $0, $0, loop (-3)
        0x0000_0000, // nop
    ];

    let (mut interp, mut jit) =
        setup_pair(0x8000_0200, &standard_exception_handler(), 0x0200, prog);

    interp.step_frame();
    jit.step_frame();
    assert_systems_bit_exact(&mut interp, &mut jit, "after 1 frame with Timer2 IRQs");

    // Roundtrip savestate into a fresh JIT system and run 2 more frames.
    let saved = jit.save_state();
    let mut restored = System::new(Region::Ntsc, PowerOn::default());
    if ps1_r3000_jit::is_supported() {
        restored.set_cpu_runner(Some(Box::new(R3000Jit::new().expect("JIT init"))));
    }
    restored.load_state(&saved).expect("savestate loads");

    for frame in 0..2 {
        interp.step_frame();
        restored.step_frame();
        assert_systems_bit_exact(&mut interp, &mut restored, &format!("post-load frame {frame}"));
    }
}

#[test]
fn jit_matches_interpreter_on_branch_links_delay_faults_and_load_cancellations() {
    let prog: &[u32] = &[
        0x3C1C_8000, // lui   $gp, 0x8000
        0x3C01_1111, // lui   $1, 0x1111
        0x3421_2222, // ori   $1, $1, 0x2222
        0xAF81_1000, // sw    $1, 0x1000($gp)
        0x3C02_3333, // lui   $2, 0x3333
        0x3442_4444, // ori   $2, $2, 0x4444
        0xAF82_1004, // sw    $2, 0x1004($gp)
        // Double load to same register: second load cancels first!
        0x8F83_1000, // lw    $3, 0x1000($gp)
        0x8F83_1004, // lw    $3, 0x1004($gp)
        0x0060_2021, // addu  $4, $3, $0   (must see OLD $3 = 0, NOT 0x1111_2222!)
        0x0060_2821, // addu  $5, $3, $0   (must see 0x3333_4444!)
        // ALU write cancelling pending load to same register:
        0x8F86_1000, // lw    $6, 0x1000($gp)
        0x2406_0099, // addiu $6, $0, 0x99 (cancels pending load!)
        0x00C0_3821, // addu  $7, $6, $0   (must be 0x99!)
        // Pending load followed by overflowing ADD using OLD value!
        0x3C08_7FFF, // lui   $8, 0x7FFF
        0x3508_FFFF, // ori   $8, $8, 0xFFFF (i32::MAX)
        0x8F88_1000, // lw    $8, 0x1000($gp) (pending load $8 = 0x1111_2222)
        0x2109_0001, // addi  $9, $8, 1     (reads OLD $8 = i32::MAX -> OVERFLOW TRAP, commits $8!)
        // All branch variants + BLTZAL/BGEZAL (not taken STILL links $31!) + JALR $t0, $t0
        0x240A_FFFF, // addiu $10, $0, -1
        0x240B_0001, // addiu $11, $0, 1
        0x0550_0002, // bltzal $10, +2 (taken, links $31)
        0x03E0_6021, // addu  $12, $31, $0 (delay slot sees NEW $31!)
        0x240C_DEAD, // skipped
        0x0570_0002, // bltzal $11, +2 (NOT taken, STILL links $31!)
        0x03E0_6821, // addu  $13, $31, $0
        0x0551_0002, // bgezal $10, +2 (NOT taken, STILL links $31!)
        0x03E0_7021, // addu  $14, $31, $0
        0x0571_0002, // bgezal $11, +2 (taken, links $31)
        0x03E0_7821, // addu  $15, $31, $0
        0x240F_DEAD, // skipped
        0x1940_0002, // blez  $10, +2 (taken)
        0x0000_0000, // nop
        0x2410_DEAD, // skipped
        0x1D60_0002, // bgtz  $11, +2 (taken)
        0x0000_0000, // nop
        0x2411_DEAD, // skipped
        // JALR with rd == rs! Target is 0x8000_0200 + 39*4 = 0x8000_029C
        0x3C10_8000, // lui   $16, 0x8000
        0x3610_02A0, // ori   $16, $16, 0x02A0 (points 2 words ahead of jalr)
        0x0200_8009, // jalr  $16, $16 (jumps to OLD $16, writes link to $16!)
        0x0200_8821, // addu  $17, $16, $0 (delay slot sees NEW $16!)
        // Target 0x8000_02A0: taken branch with misaligned LW in delay slot (tests BD/BT/TAR!)
        0x1000_0002, // beq   $0, $0, +2 (taken)
        0x8F92_1001, // lw    $18, 0x1001($gp) (faults inside taken branch delay slot!)
        0x2413_00AA, // reached after handler skips branch+delay (+8)
        0x1000_FFFF, // beq   $0, $0, -1
        0x0000_0000, // nop
    ];

    let (mut interp, mut jit) =
        setup_pair(0x8000_0200, &standard_exception_handler(), 0x0200, prog);
    interp.run_cycles(800);
    jit.run_cycles(800);

    assert_eq!(interp.cpu.regs[4], 0);
    assert_eq!(interp.cpu.regs[5], 0x3333_4444);
    assert_eq!(interp.cpu.regs[7], 0x99);
    assert_eq!(interp.cpu.regs[8], 0x1111_2222);
    assert_eq!(interp.cpu.regs[19], 0xAA);
    assert_systems_bit_exact(&mut interp, &mut jit, "branch links + delay faults + load cancels");
}

#[test]
fn jit_matches_interpreter_in_stock_2mib_mirroring_mode() {
    let prog: &[u32] = &[
        0x3C01_8000, // lui   $1, 0x8000
        0x3C02_8020, // lui   $2, 0x8020
        0x3C03_8040, // lui   $3, 0x8040
        0x3C04_A060, // lui   $4, 0xA060 (KSEG1 mirror)
        0x3C05_1234, // lui   $5, 0x1234
        0x34A5_5678, // ori   $5, $5, 0x5678
        0xAC45_2000, // sw    $5, 0x2000($2) (write via 0x8020_2000)
        0x8C26_2000, // lw    $6, 0x2000($1) (read via 0x8000_2000)
        0x8C67_2000, // lw    $7, 0x2000($3) (read via 0x8040_2000)
        0x8C88_2000, // lw    $8, 0x2000($4) (read via 0xA060_2000)
        0xA465_2002, // sh    $5, 0x2002($3) (halfword write via mirror)
        0x9429_2002, // lhu   $9, 0x2002($1)
        0xA085_2000, // sb    $5, 0x2000($4) (byte write via KSEG1 mirror)
        0x904A_2000, // lbu   $10, 0x2000($2)
        // LWC2 / SWC2 across mirrors (GTE $0 = VXY0, full 32-bit)
        0xC840_2000, // lwc2  $0, 0x2000($2)
        0xE860_2010, // swc2  $0, 0x2010($3)
        0x8C2B_2010, // lw    $11, 0x2010($1)
        0x0000_0000, // nop
        0x1000_FFFF, // beq   $0, $0, -1
        0x0000_0000, // nop
    ];

    let (mut interp, mut jit) =
        setup_pair(0x8001_0000, &standard_exception_handler(), 0x0001_0000, prog);
    interp.run_cycles(500);
    jit.run_cycles(500);

    assert_eq!(interp.cpu.regs[6], 0x1234_5678);
    assert_eq!(interp.cpu.regs[7], 0x1234_5678);
    assert_eq!(interp.cpu.regs[8], 0x1234_5678);
    assert_eq!(interp.cpu.regs[9], 0x5678);
    assert_eq!(interp.cpu.regs[10], 0x78);
    assert_eq!(interp.cpu.regs[11], 0x5678_5678);
    assert_systems_bit_exact(&mut interp, &mut jit, "stock 2 MiB mirroring parity");
}

#[test]
fn jit_matches_interpreter_in_expanded_8mib_mode_with_upper_code_and_smc() {
    let mut interp = System::new_with_ram(Region::Ntsc, PowerOn::default(), EXPANDED_RAM_BYTES);
    let mut jit = System::new_with_ram(Region::Ntsc, PowerOn::default(), EXPANDED_RAM_BYTES);

    // Main program at 0x8001_0000:
    // 1. Writes distinct values to 0x8000_2000, 0x8020_2000, 0x8040_2000, 0x807F_FFFC
    //    and reads them back (both KSEG0 fast path and KSEG1 slow path + LWC2/SWC2).
    // 2. Calls upper-RAM subroutine at 0x8040_1000 via JAL.
    // 3. Self-modifies an instruction at 0x8040_1000 via KSEG0 store, flushes I-cache via
    //    KSEG1/new address, and calls 0x8040_1000 again via indirect JALR.
    // 4. Triggers DMA6 OTC into 0x0070_100C and jumps to upper-RAM code at 0x8070_2000.
    let main_prog: &[u32] = &[
        0x3C01_8000, // lui   $1, 0x8000
        0x3C02_8020, // lui   $2, 0x8020
        0x3C03_8040, // lui   $3, 0x8040
        0x3C04_8080, // lui   $4, 0x8080 (0x8080_0000 - 4 = 0x807F_FFFC)
        0x3C05_1111, // lui   $5, 0x1111
        0x34A5_0001, // ori   $5, $5, 0x0001
        0x3C06_2222, // lui   $6, 0x2222
        0x34C6_0002, // ori   $6, $6, 0x0002
        0x3C07_4444, // lui   $7, 0x4444
        0x34E7_0003, // ori   $7, $7, 0x0003
        0x3C08_7777, // lui   $8, 0x7777
        0x3508_0004, // ori   $8, $8, 0x0004
        0xAC25_2000, // sw    $5, 0x2000($1)
        0xAC46_2000, // sw    $6, 0x2000($2)
        0xAC67_2000, // sw    $7, 0x2000($3)
        0xAC88_FFFC, // sw    $8, -4($4)
        0x8C29_2000, // lw    $9,  0x2000($1)
        0x8C4A_2000, // lw    $10, 0x2000($2)
        0x8C6B_2000, // lw    $11, 0x2000($3)
        0x8C8C_FFFC, // lw    $12, -4($4)
        // LWC2 / SWC2 in upper 6 MiB (GTE $0 = VXY0, full 32-bit)
        0xC860_2000, // lwc2  $0, 0x2000($3) -> reads 0x8040_2000
        0xE840_2020, // swc2  $0, 0x2020($2) -> writes 0x8020_2020
        0x8C4D_2020, // lw    $13, 0x2020($2)
        // Call upper-RAM subroutine at 0x8040_1000 via JAL ($15 = $14 + 5 = 0x15)
        0x0C10_0400, // jal   0x8040_1000
        0x240E_0010, // addiu $14, $0, 0x10 (delay slot)
        // SMC: patch 0x8040_1000 from `addiu $15, $14, 5` to `addiu $15, $14, 0x42`
        0x3C10_25CF, // lui   $16, 0x25CF
        0x3610_0042, // ori   $16, $16, 0x0042 (addiu $15, $14, 0x42)
        0xAC70_1000, // sw    $16, 0x1000($3) -> overwrites 0x8040_1000 (triggers JIT SMC!)
        // Indirect jump to upper-RAM helper at 0x8070_2000 via JALR (also evicts L1 line 0!)
        0x3C11_8070, // lui   $17, 0x8070
        0x3631_2000, // ori   $17, $17, 0x2000
        0x0220_F809, // jalr  $31, $17
        0x0000_0000, // nop
        // Re-call patched 0x8040_1000 via JAL: must execute patched `addiu $15, $14, 0x42`
        // ($14 is now 0x30, so $15 must become 0x72, NOT stale 0x35!)
        0x0C10_0400, // jal   0x8040_1000
        0x0000_0000, // nop
        // Trigger DMA6 OTC in upper RAM at 0x0070_100C (4 words)
        0x3C12_1F80, // lui   $18, 0x1F80
        0x3C13_0800, // lui   $19, 0x0800
        0xAE53_10F0, // sw    $19, 0x10F0($18) (DPCR enable DMA6)
        0x3C13_0070, // lui   $19, 0x0070
        0x3673_100C, // ori   $19, $19, 0x100C
        0xAE53_10E0, // sw    $19, 0x10E0($18) (D6_MADR)
        0x2413_0004, // addiu $19, $0, 4
        0xAE53_10E4, // sw    $19, 0x10E4($18) (D6_BCR)
        0x3C13_1100, // lui   $19, 0x1100
        0x3673_0002, // ori   $19, $19, 0x0002
        0xAE53_10E8, // sw    $19, 0x10E8($18) (D6_CHCR start)
        // Read back DMA6 OTC output from 0x8070_100C and 0x8070_1000
        0x3C15_8070, // lui   $21, 0x8070
        0x8EB4_100C, // lw    $20, 0x100C($21)
        0x8EB6_1000, // lw    $22, 0x1000($21)
        0x0000_0000, // nop
        0x1000_FFFF, // beq   $0, $0, -1
        0x0000_0000, // nop
    ];

    // Upper-RAM subroutine at 0x8040_1000 (initially `addiu $15, $14, 5; jr $ra; nop`)
    let upper_sub_40: &[u32] = &[
        0x25CF_0005, // addiu $15, $14, 5
        0x03E0_0008, // jr    $ra
        0x0000_0000, // nop
    ];

    // Upper-RAM subroutine at 0x8070_2000 (loads from 0x807F_FFFC in delay slot of jr!)
    let upper_sub_70: &[u32] = &[
        0x3C18_8080, // lui   $24, 0x8080
        0x25CE_0020, // addiu $14, $14, 0x20
        0x03E0_0008, // jr    $ra
        0x8F19_FFFC, // lw    $25, -4($24) (load in branch delay slot from top of 8 MiB!)
    ];

    let handler = standard_exception_handler();
    for sys in [&mut interp, &mut jit] {
        write_ram_words(sys, 0x0000_0080, &handler);
        write_ram_words(sys, 0x0001_0000, main_prog);
        write_ram_words(sys, 0x0040_1000, upper_sub_40);
        write_ram_words(sys, 0x0070_2000, upper_sub_70);
        sys.cpu.cop0.sr = 0x4000_0401;
        sys.cpu.icache.control = 0x0001_E988;
        sys.cpu.set_pc(0x8001_0000);
    }

    if ps1_r3000_jit::is_supported() {
        let runner = R3000Jit::new().expect("x86_64 Unix JIT initializes");
        jit.set_cpu_runner(Some(Box::new(runner)));
    }

    interp.run_cycles(2000);
    jit.run_cycles(2000);

    assert_eq!(interp.cpu.regs[9], 0x1111_0001);
    assert_eq!(interp.cpu.regs[10], 0x2222_0002);
    assert_eq!(interp.cpu.regs[11], 0x4444_0003);
    assert_eq!(interp.cpu.regs[12], 0x7777_0004);
    assert_eq!(interp.cpu.regs[13], 0x4444_0003);
    assert_eq!(interp.cpu.regs[14], 0x30);
    assert_eq!(interp.cpu.regs[15], 0x72);
    assert_eq!(interp.cpu.regs[20], 0x0070_1008);
    assert_eq!(interp.cpu.regs[22], 0x00FF_FFFF);
    assert_eq!(interp.cpu.regs[25], 0x7777_0004);
    assert_systems_bit_exact(
        &mut interp,
        &mut jit,
        "expanded 8 MiB parity + upper code + SMC + DMA",
    );

    // Verify savestate roundtrip with JIT attached in 8 MiB mode.
    let saved = jit.save_state();
    let mut restored = System::new(Region::Ntsc, PowerOn::default());
    if ps1_r3000_jit::is_supported() {
        restored.set_cpu_runner(Some(Box::new(R3000Jit::new().expect("JIT init"))));
    }
    restored.load_state(&saved).expect("8 MiB savestate loads into JIT system");
    interp.run_cycles(200);
    restored.run_cycles(200);
    assert_systems_bit_exact(&mut interp, &mut restored, "post-load 8 MiB JIT parity");
}
