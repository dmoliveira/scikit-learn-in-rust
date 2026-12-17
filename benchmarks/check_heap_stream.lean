import HeapStream

open HeapStream HeapRepair RollingOrder

-- Emit the physical state of the proved program. The Rust companion
-- checks against its own maps and sorts the input suffix independently.
-- Keys 0..3 represent -0, +0, the first positive subnormal and MAX.
def snapshot (w : Nat) (s : State) : Keys :=
  [s.oldest, (answer w s).getD 4] ++ s.values ++
    view w s.index.slots ++ view w s.index.pos

def main : IO Unit := do
  for w in [1:7] do
    for rank in [1:w+1] do
      for code in [0:3^w] do
        let raw := (List.range w).map fun i => (code / 3^i) % 3
        -- Vary the cursor while reaching every ternary retained window.
        let past := List.replicate (code % w) 3 ++ raw
        let more := 3 :: raw.reverse
        let advance := step w rank
        let start := past.scanl advance empty
        let live := start.getLastD empty
        let saved := load rank (errors live)
        let uninterrupted := (start ++ (more.scanl advance live).tail).map (snapshot w)
        let restarted := (more.scanl advance saved).map (snapshot w)
        IO.println s!"[{w},{rank},{past},{more},{uninterrupted},{restarted}]"
