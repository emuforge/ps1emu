//! Runs the external `SingleStepTests/r3000` (MIT) `.json.bin` instruction tests
//! directly against `ps1_r3000::Cpu`.
//!
//! Looks for test files in `$PS1_R3000_TESTS` or `/home/thelamer/emuforge/chip-tests/r3000/v1`.
//! Passes with a printed note when the external test directory is not present.
#![forbid(unsafe_code)]

use std::collections::HashMap;
use std::path::PathBuf;

use ps1_r3000::{Bus, Cpu};

const ACTION_READ: u32 = 1;
const ACTION_WRITE: u32 = 2;
const ACTION_FETCH: u32 = 4;

#[derive(Debug)]
struct State {
    regs: [u32; 32],
    hi: u32,
    lo: u32,
    epc: u32,
    tar: u32,
    cause: u32,
    pc: u32,
    branch_target: u32,
    branch_slot: bool,
    branch_take: bool,
    load_target: i32,
    load_val: u32,
}

#[derive(Debug)]
struct CycleEvent {
    val: u32,
    actions: u32,
    addr: u32,
    sz: u32,
}

#[derive(Debug)]
struct SingleTest {
    name: String,
    opcode: u32,
    opcode_addr: u32,
    initial: State,
    final_state: State,
    cycles: Vec<CycleEvent>,
}

fn read_u32(buf: &[u8], ptr: &mut usize) -> u32 {
    let v = u32::from_le_bytes(buf[*ptr..*ptr + 4].try_into().unwrap());
    *ptr += 4;
    v
}

fn read_i32(buf: &[u8], ptr: &mut usize) -> i32 {
    let v = i32::from_le_bytes(buf[*ptr..*ptr + 4].try_into().unwrap());
    *ptr += 4;
    v
}

fn read_i64(buf: &[u8], ptr: &mut usize) -> i64 {
    let v = i64::from_le_bytes(buf[*ptr..*ptr + 8].try_into().unwrap());
    *ptr += 8;
    v
}

fn parse_state(buf: &[u8], ptr: &mut usize) -> State {
    let mut regs = [0u32; 32];
    for r in &mut regs {
        *r = read_u32(buf, ptr);
    }
    let hi = read_u32(buf, ptr);
    let lo = read_u32(buf, ptr);
    let epc = read_u32(buf, ptr);
    let tar = read_u32(buf, ptr);
    let cause = read_u32(buf, ptr);
    let pc = read_u32(buf, ptr);
    let branch_target = read_u32(buf, ptr);
    let branch_slot = read_u32(buf, ptr) != 0;
    let branch_take = read_u32(buf, ptr) != 0;
    let load_target = read_i32(buf, ptr);
    let load_val = read_u32(buf, ptr);
    State {
        regs,
        hi,
        lo,
        epc,
        tar,
        cause,
        pc,
        branch_target,
        branch_slot,
        branch_take,
        load_target,
        load_val,
    }
}

fn parse_bin_file(buf: &[u8]) -> Vec<SingleTest> {
    let mut ptr = 0usize;
    let num_tests = read_i32(buf, &mut ptr) as usize;
    let mut out = Vec::with_capacity(num_tests);
    for _ in 0..num_tests {
        let name_len = usize::from(buf[ptr]).min(50);
        let name = String::from_utf8_lossy(&buf[ptr + 1..ptr + 1 + name_len]).into_owned();
        ptr += 51;
        let opcode = read_u32(buf, &mut ptr);
        let opcode_addr = read_u32(buf, &mut ptr);
        let initial = parse_state(buf, &mut ptr);
        let final_state = parse_state(buf, &mut ptr);
        let num_cycles = read_u32(buf, &mut ptr) as usize;
        let mut cycles = Vec::with_capacity(num_cycles);
        for _ in 0..num_cycles {
            let val = read_i64(buf, &mut ptr) as u32;
            let actions = read_u32(buf, &mut ptr);
            let addr = read_i64(buf, &mut ptr) as u32;
            let sz = read_u32(buf, &mut ptr);
            cycles.push(CycleEvent { val, actions, addr, sz });
        }
        out.push(SingleTest { name, opcode, opcode_addr, initial, final_state, cycles });
    }
    out
}

struct TraceBus {
    opcode_addr: u32,
    opcode: u32,
    mem: HashMap<u32, u8>,
    written: HashMap<u32, u8>,
}

impl TraceBus {
    fn from_test(t: &SingleTest) -> Self {
        let mut mem = HashMap::new();
        for c in &t.cycles {
            if (c.actions & ACTION_READ) != 0 {
                let bytes = c.val.to_le_bytes();
                for (i, &b) in bytes.iter().enumerate().take(c.sz.min(4) as usize) {
                    mem.insert(c.addr.wrapping_add(i as u32), b);
                }
            }
        }
        Self { opcode_addr: t.opcode_addr, opcode: t.opcode, mem, written: HashMap::new() }
    }
}

impl Bus for TraceBus {
    fn fetch32(&mut self, addr: u32) -> u32 {
        assert_eq!(addr, self.opcode_addr, "unexpected fetch address");
        self.opcode
    }

    fn read8(&mut self, addr: u32) -> u8 {
        self.mem.get(&addr).copied().unwrap_or(0)
    }

    fn read16(&mut self, addr: u32) -> u16 {
        let b0 = self.read8(addr);
        let b1 = self.read8(addr.wrapping_add(1));
        u16::from_le_bytes([b0, b1])
    }

    fn read32(&mut self, addr: u32) -> u32 {
        let b0 = self.read8(addr);
        let b1 = self.read8(addr.wrapping_add(1));
        let b2 = self.read8(addr.wrapping_add(2));
        let b3 = self.read8(addr.wrapping_add(3));
        u32::from_le_bytes([b0, b1, b2, b3])
    }

    fn write8(&mut self, addr: u32, value: u8) {
        self.mem.insert(addr, value);
        self.written.insert(addr, value);
    }

    fn write16(&mut self, addr: u32, value: u16) {
        let bytes = value.to_le_bytes();
        for (i, b) in bytes.into_iter().enumerate() {
            self.write8(addr.wrapping_add(i as u32), b);
        }
    }

    fn write32(&mut self, addr: u32, value: u32) {
        let bytes = value.to_le_bytes();
        for (i, b) in bytes.into_iter().enumerate() {
            self.write8(addr.wrapping_add(i as u32), b);
        }
    }
}

fn find_test_dir() -> Option<PathBuf> {
    if let Ok(p) = std::env::var("PS1_R3000_TESTS") {
        let pb = PathBuf::from(p);
        if pb.is_dir() {
            return Some(pb);
        }
    }
    let default = PathBuf::from("/home/thelamer/emuforge/chip-tests/r3000/v1");
    if default.is_dir() {
        return Some(default);
    }
    None
}

#[test]
fn single_step_r3000_instruction_suite_matches_expected_state() {
    let Some(dir) = find_test_dir() else {
        eprintln!(
            "note: SingleStepTests/r3000 not found (set PS1_R3000_TESTS to run external CPU tests)"
        );
        return;
    };

    let mut files: Vec<PathBuf> = std::fs::read_dir(&dir)
        .expect("read test dir")
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.extension().is_some_and(|e| e == "bin"))
        .collect();
    files.sort();
    assert!(!files.is_empty(), "expected .json.bin files in {}", dir.display());

    let mut total_cases = 0usize;
    let mut failures = Vec::new();

    for path in &files {
        let fname = path.file_name().unwrap().to_string_lossy().into_owned();
        let data = std::fs::read(path).expect("read .json.bin");
        let tests = parse_bin_file(&data);

        for t in &tests {
            total_cases += 1;
            let mut cpu = Cpu::new();
            cpu.regs = t.initial.regs;
            cpu.hi = t.initial.hi;
            cpu.lo = t.initial.lo;
            cpu.cop0.epc = t.initial.epc;
            cpu.cop0.tar = t.initial.tar;
            cpu.cop0.cause = t.initial.cause;
            cpu.cop0.sr = 0; // BEV = 0 so exceptions go to 0x8000_0080
            cpu.pc = t.initial.pc;
            cpu.in_delay_slot = t.initial.branch_slot;
            cpu.branch_taken = t.initial.branch_take;
            cpu.next_pc = if t.initial.branch_slot && t.initial.branch_take {
                t.initial.branch_target
            } else {
                t.initial.pc.wrapping_add(4)
            };
            cpu.load_delay = if t.initial.load_target > 0 {
                (t.initial.load_target as u8, t.initial.load_val)
            } else {
                (0, 0)
            };

            let mut bus = TraceBus::from_test(t);
            cpu.step_flat_test(&mut bus);

            let mut errs = Vec::new();
            if cpu.regs != t.final_state.regs {
                for i in 0..32 {
                    if cpu.regs[i] != t.final_state.regs[i] {
                        errs.push(format!(
                            "R{i}: got 0x{:08X}, exp 0x{:08X}",
                            cpu.regs[i], t.final_state.regs[i]
                        ));
                    }
                }
            }
            if cpu.hi != t.final_state.hi {
                errs.push(format!("hi: got 0x{:08X}, exp 0x{:08X}", cpu.hi, t.final_state.hi));
            }
            if cpu.lo != t.final_state.lo {
                errs.push(format!("lo: got 0x{:08X}, exp 0x{:08X}", cpu.lo, t.final_state.lo));
            }
            if cpu.pc != t.final_state.pc {
                errs.push(format!("pc: got 0x{:08X}, exp 0x{:08X}", cpu.pc, t.final_state.pc));
            }
            if cpu.cop0.epc != t.final_state.epc {
                errs.push(format!(
                    "epc: got 0x{:08X}, exp 0x{:08X}",
                    cpu.cop0.epc, t.final_state.epc
                ));
            }
            if cpu.cop0.tar != t.final_state.tar {
                errs.push(format!(
                    "tar: got 0x{:08X}, exp 0x{:08X}",
                    cpu.cop0.tar, t.final_state.tar
                ));
            }
            if cpu.cop0.cause != t.final_state.cause {
                errs.push(format!(
                    "cause: got 0x{:08X}, exp 0x{:08X}",
                    cpu.cop0.cause, t.final_state.cause
                ));
            }
            if cpu.in_delay_slot != t.final_state.branch_slot {
                errs.push(format!(
                    "branch.slot: got {}, exp {}",
                    cpu.in_delay_slot, t.final_state.branch_slot
                ));
            }
            if cpu.branch_taken != t.final_state.branch_take {
                errs.push(format!(
                    "branch.take: got {}, exp {}",
                    cpu.branch_taken, t.final_state.branch_take
                ));
            }
            if cpu.in_delay_slot && cpu.branch_taken && cpu.next_pc != t.final_state.branch_target {
                errs.push(format!(
                    "branch.target: got 0x{:08X}, exp 0x{:08X}",
                    cpu.next_pc, t.final_state.branch_target
                ));
            }
            let got_load_target =
                if cpu.load_delay.0 == 0 { -1 } else { i32::from(cpu.load_delay.0) };
            let exp_load_target =
                if t.final_state.load_target <= 0 { -1 } else { t.final_state.load_target };
            if got_load_target != exp_load_target
                || (exp_load_target > 0 && cpu.load_delay.1 != t.final_state.load_val)
            {
                errs.push(format!(
                    "load_delay: got ({got_load_target}, 0x{:08X}), exp ({exp_load_target}, 0x{:08X})",
                    cpu.load_delay.1, t.final_state.load_val
                ));
            }
            let mut exp_written: HashMap<u32, u8> = HashMap::new();
            for c in &t.cycles {
                if (c.actions & ACTION_WRITE) != 0 && (c.actions & ACTION_FETCH) == 0 {
                    let bytes = c.val.to_le_bytes();
                    for (i, &b) in bytes.iter().enumerate().take(c.sz.min(4) as usize) {
                        exp_written.insert(c.addr.wrapping_add(i as u32), b);
                    }
                }
            }
            for (&addr, &exp_byte) in &exp_written {
                let got_byte = bus.mem.get(&addr).copied().unwrap_or(0);
                if got_byte != exp_byte {
                    errs.push(format!(
                        "write[0x{addr:08X}]: got 0x{got_byte:02X}, exp 0x{exp_byte:02X}"
                    ));
                }
            }
            if exp_written.is_empty() && !bus.written.is_empty() {
                errs.push(format!("unexpected writes: {:?}", bus.written));
            }

            if !errs.is_empty() {
                failures.push(format!(
                    "{fname} [{}] op=0x{:08X}: {}",
                    t.name,
                    t.opcode,
                    errs.join("; ")
                ));
                if failures.len() >= 25 {
                    break;
                }
            }
        }
        if failures.len() >= 25 {
            break;
        }
    }

    assert!(
        failures.is_empty(),
        "SingleStepTests/r3000 failures (showing first {} of checked {}):\n{}",
        failures.len(),
        total_cases,
        failures.join("\n")
    );
    eprintln!(
        "SingleStepTests/r3000: passed all {total_cases} cases across {} files!",
        files.len()
    );
}
