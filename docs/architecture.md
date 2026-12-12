# Architecture

How ps1emu is put together, and how its parts run and talk to each other. Nothing is
built yet, so this only says what belongs here. Write each part with its code:

- **The parts:** the crates and the main files, and what each has.
- **Time:** the console's clocks, which part leads, in which order the others run, and
  when they have to catch up.
- **How they talk:** for each pair of processors and chips, where they meet, such as
  shared memory, ports, interrupts and DMA. Also who can stop or hold up whom.
- **What runs late,** and why nothing can see that.
- **Pictures, sound and savestates:** what the core gives a front end.
