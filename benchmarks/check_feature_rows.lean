import HashRows

open FeatureRows HashRows

-- One line per batch. A table of 2 * column + positive_bit comes
-- from an independent hash, followed by rows of single-digit token IDs.
-- Use a dash for an empty row, including between two occupied rows.
def parseRow (s : String) : Option (List Nat) := do
  if s == "-" then return []
  s.toList.mapM fun c => do
    guard ('0' ≤ c ∧ c ≤ '5')
    return c.toNat - '0'.toNat

def report (rows : List (SparseVariance.Row Int)) : IO Unit := do
  let b := pack rows
  IO.println s!"[{b.index.ptr},{b.index.cols},{b.values}]"

def batch (table : List Nat) (docs : List (List Nat)) : IO Unit := do
  if table.isEmpty then
    let axis := [0,1,3,4,5]
    let record := fun (xs : List Nat) =>
      ((List.range 6).filter xs.contains).map fun t => (t, if t == 0 then 0 else (xs.count t : Int))
    report (docs.map fun xs => dictionary axis (record xs))
    return
  let key := fun t => table[t]!.div 2
  let positive := fun t => table[t]! % 2 == 1
  let counts := docs.map (buckets key (signed positive))
  report counts
  report (counts.map flags)
  -- Input weights in quarters. Filter before casting, so ID 3
  -- contributes a stored zero. IDs 2 and 5 emit nothing.
  let raw := fun t => ([4,4,0,1,-4,0] : List Int)[t]!
  let cast := fun t => (if positive t then raw t else -raw t).tdiv 4
  let reduce := total cast (· + ·) 0
  report (docs.map fun xs => buckets key reduce (xs.filter fun t => raw t != 0))
  -- Short base-seven words make the order inside each bucket observable.
  report (docs.map (buckets key (total (fun t => (t : Int) + 1) (fun n x => 7*n+x) 0)))

def main : IO Unit := do
  let input ← IO.getStdin
  repeat
    let line ← input.getLine
    if line.isEmpty then break
    let header :: rows := line.trimAscii.toString.splitOn | throw (IO.userError "missing batch")
    let some table := if header == "-" then some [] else (header.splitOn ",").mapM String.toNat?
      | throw (IO.userError "bad bucket table")
    let some docs := rows.mapM parseRow | throw (IO.userError "bad row")
    batch table docs
