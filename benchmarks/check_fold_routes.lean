import TargetStream

open TargetStream

-- One chronological tape for both calls, with no class or call boundaries.
-- Record the bounds requested by the model independently of the returns.
structure Tape where
  pending : List Nat
  seen : List Nat := []
  valid : Bool := true
  deriving BEq

def readIndex : Source Tape := fun i t =>
  match t.pending with
  | j :: rest =>
    if h : j < i+1 then (⟨j, h⟩, { t with pending := rest, seen := i :: t.seen })
    else (0, { t with valid := false })
  | [] => (0, { t with valid := false })

def step (k : Nat) (byClass : Bool) (ys : List Nat) (t : Tape) :
    IO (Option (List Nat) × Tape) := do
  let n := ys.length
  let raw := fun i => ys.getD i 0
  let keys := ys.eraseDups.mergeSort
  let code := ClassColumns.slot keys ∘ raw
  let result := plan readIndex byClass n k raw t
  unless result == plan readIndex byClass n k code t do
    throw (IO.userError "coding changed a plan")
  unless result.2 == advance readIndex t (schedule byClass n k raw) do
    throw (IO.userError "incorrect stream position")
  if let some ids := result.1 then
    let rows := List.range n
    let d := fun i => ids.getD i n
    let checked := TargetSplits.assign n (CrossFit.stratified n d) k
    unless checked.map (rows.map ·) == some ids do
      throw (IO.userError "IDs did not yield a complementary plan")
    -- Compare in-place swaps with the indexed trace for each buffer.
    let groups := if byClass then ClassRuns.visit n raw else [rows]
    let mut cursor := t
    for g in groups do
      let trace := draws readIndex g.length cursor
      let (a, after) := swapLoop readIndex g.length g.toArray (by simp) cursor
      unless a.toList == Sampling.reshuffle trace.1 g && after == trace.2 do
        throw (IO.userError "interleaved swaps disagreed")
      cursor := after
    unless cursor == result.2 do throw (IO.userError "unused shuffle")
  return result

def render (ids : Option (List Nat)) := (ids.map toString).getD "null"

def main : IO Unit := do
  let input ← IO.getStdin
  repeat
    let line ← input.getLine
    if line.isEmpty then break
    let some (n :: k :: a :: b :: xs) := line.trimAscii.toString.splitOn |>.mapM String.toNat?
      | throw (IO.userError "invalid plan")
    let ys := xs.take n
    let (left, mid) ← step k (a == 1) ys { pending := xs.drop n }
    let (right, final) ← step k (b == 1) ys mid
    unless final.valid && final.pending.isEmpty do throw (IO.userError "invalid draw tape")
    IO.println s!"[{render left}, {render right}, {final.seen.reverse}]"
