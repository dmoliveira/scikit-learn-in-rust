import FoldReplay

open FoldReplay CrossFit

def lists (q : Fold) := [q.train, q.test]

-- Test both sorts of information loss independently. Even a one-bit
-- word can preserve membership on two folds but lose training order.
def writes (n k : Nat) (plan : Nat → Fold) : IO (List Nat) := do
  let mut results := []
  for revTrain in [false, true] do
    for revTest in [false, true] do
      let p : Nat → Fold := fun f =>
        let q := plan f
        ⟨if revTrain then q.train.reverse else q.train,
         if revTest then q.test.reverse else q.test⟩
      let some ids := TargetSplits.assign n p k
        | throw (IO.userError "reversing a side changed membership")
      let mut code := 0
      for w in [:4] do
        let saved := pack w n ids
        if (List.range k).all fun f => lists (pair saved f) == lists (p f) then
          code := code + 2^w
      results := code :: results
  return results.reverse

def main : IO Unit := do
  let input ← IO.getStdin
  repeat
    let line ← input.getLine
    if line.isEmpty then break
    let some (k :: width :: ys) := line.trimAscii.toString.splitOn |>.mapM String.toNat?
      | throw (IO.userError "invalid labels")
    let label := fun i => ys.getD i 0
    let n := ys.length
    if !(ClassRuns.visit n label).any (fun g => k ≤ g.length) then
      IO.println "null"
      continue
    let saved := save n k label
    let plan := pair saved
    let mut pairs := []
    for f in [:k] do
      let q := plan f
      unless SplitSnapshots.masked (fun i => n - i) (mask saved f) ==
          q.train.map (fun i => n - i) do
        throw (IO.userError "column order changed")
      pairs := lists q :: pairs
    let signed := (List.range (2*k+2)).map fun (i : Nat) =>
      (resolve k ((i : Int) - k - 1)).getD k
    let exact ← writes n k plan
    IO.println s!"[{pairs.reverse},{signed},{gate ys width},{exact}]"
