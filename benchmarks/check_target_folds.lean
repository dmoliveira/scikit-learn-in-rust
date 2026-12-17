import ClassRuns
import TargetFolds

open TargetEncoding

-- Reconstruct the ascending complementary pairs and run the explicit
-- reader. Out-of-range or gapped IDs cannot round trip.
def replay (n k : Nat) (d : Nat → Nat) : IO Unit := do
  let some v := TargetSplits.assign n (CrossFit.stratified n d) k | IO.println "null"
  IO.println ((List.range n).map v)

def regression (k : Nat) (rows : List Nat) : IO Unit := do
  let n := rows.length
  let plan := TargetFolds.block n k rows
  let d := TargetFolds.labels n k rows
  let domain := List.range n
  let checked := TargetSplits.assign n plan k
  if !(domain.all (fun i => d i < n)) then
    unless checked.isNone do throw (IO.userError "accepted a repeated position")
    IO.println "null"
    return
  let native := Stratified.scatter (TargetFolds.updates plan k)
  unless checked.map (domain.map ·) == some (domain.map d) && domain.map native == domain.map d do
    throw (IO.userError "different fold IDs")
  let order := rowOrder n d
  let cells ← domain.mapM fun i => do
    let some q := encode exactStats d (· % 2) i order (fun j => 3 ^ j) true
      (fun s => s.data.1) (TargetBlock.estimate (some 2)) | throw (IO.userError "missing cell")
    return [q.num, (q.den : Int)]
  IO.println s!"[{domain.map d}, {cells}]"

-- One supplied bounded swap index per noninitial class position, stored
-- at the corresponding original row. No generator implementation in Lean.
def classification (k : Nat) (ys tape : List Nat) : IO Unit := do
  let n := ys.length
  let label := fun i => ys.getD i 0
  let groups := ClassRuns.visit n label
  if !(groups.any (fun rows => k ≤ rows.length)) then
    IO.println "null"
    return
  let shuffle := if tape.isEmpty then Stratified.unshuffled else
    Stratified.shuffled fun rows i =>
      ⟨tape.getD (rows.getD i 0) 0 % (i+1), Nat.mod_lt _ (by omega)⟩
  let d := ClassRuns.assignments shuffle n k label
  let native := Stratified.ids shuffle n k label
  unless (List.range n).map d == (List.range n).map native do
    throw (IO.userError "different class assignment")
  replay n k d

def main : IO Unit := do
  let input ← IO.getStdin
  repeat
    let line ← input.getLine
    if line.isEmpty then break
    let kind :: fields := line.trimAscii.toString.splitOn | throw (IO.userError "empty input")
    let some (k :: xs) := fields.mapM String.toNat? | throw (IO.userError "invalid input")
    match kind with
    | "ids" => replay xs.length k (fun i => xs.getD i 0)
    | "order" => regression k xs
    | "classes" => classification k (xs.take 7) (xs.drop 7)
    | _ => throw (IO.userError "unknown case")
