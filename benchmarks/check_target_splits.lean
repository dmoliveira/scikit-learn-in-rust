import TargetSplits

open TargetSplits

-- One decoded plan per line: n, then a sequence of train:test pairs.
-- Every side in this comparison has nonempty, in-range integer rows.
def side (s : String) := (s.splitOn ",").mapM String.toNat?

def pair (s : String) : Option CrossFit.Fold := do
  let [a,b] := s.splitOn ":" | none
  return ⟨← side a, ← side b⟩

def main : IO Unit := do
  let input ← IO.getStdin
  repeat
    let line ← input.getLine
    if line.isEmpty then break
    let rows :: rest := line.trimAscii.toString.splitOn | throw (IO.userError "missing plan")
    let some n := rows.toNat? | throw (IO.userError "invalid size")
    let some fs := rest.mapM pair | throw (IO.userError "invalid pair")
    match assign n (atFold fs) fs.length with
    | none => IO.println "null"
    | some d => IO.println ((List.range n).map d)
