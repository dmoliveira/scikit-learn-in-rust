import BrierBin

open BrierBin BrierRange

def witness (q : Bin) (xs ys : List Rat) (value : Rat) : Bool :=
  let ps := xs.map (fun x => q.lo + x)
  let rs := ys.map (fun y => q.hi - y)
  ps.length == q.neg && rs.length == q.pos && ps.sum + rs.sum == q.mass &&
    (ps ++ rs).all (fun p => q.lo ≤ p && p ≤ q.hi) && Bin.brier ps rs == value

def check (q : Bin) : IO (List Nat) := do
  unless witness q (share q.neg q.needX) (share q.pos q.needY) q.least &&
      witness q (fill q.width q.neg q.mostX) (fill q.width q.pos q.mostY) q.greatest do
    throw (IO.userError "incorrect extremal forecasts")
  let margin : Rat := 1/4096
  for offset in [-margin, 0, margin] do
    let (lo, hi) := q.bounds (q.mass + offset) margin
    unless lo ≤ q.least && q.greatest ≤ hi do
      throw (IO.userError "lost an extremum after widening")
  -- A forecast grid in sixteenths gives integer losses in 1/256
  -- units. A minimizing average can still lie between grid points.
  let a := 256*q.least
  let b := 256*q.greatest
  unless 0 ≤ a && a ≤ b && b.den == 1 do
    throw (IO.userError "invalid loss range")
  return [a.num.toNat, a.den, b.num.toNat]

def main : IO Unit := do
  for i in [:4] do
    for j in [i+1:5] do
      for n in [:7] do
        for pos in [:n+1] do
          let mut frames := #[]
          for step in [:4*n+1] do
            let mass := 4*i*n + (j-i)*step
            let q : Bin := ⟨(i : Rat)/4, (j : Rat)/4, n-pos, pos, (mass : Rat)/16⟩
            frames := frames.push (← check q)
          IO.println s!"[{4*i},{4*j},{n},{pos},{frames.toList}]"
