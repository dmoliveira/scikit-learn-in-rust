import TargetPairs
import PriorUnits

open TargetPairs TargetCounts TargetCells

-- One class column per row: the held row's original class.
def heldPairs (n : Nat) (data : List Nat) : IO Unit := do
  let (labels, rest) := data.splitAt n
  let (ids, keys) := rest.splitAt n
  let y := fun i => labels.getD i 0
  let d := fun i => ids.getD i 0
  let key := fun i => keys.getD i 0
  let order := TargetEncoding.rowOrder n d
  let field : Field := ⟨key, order.mergeSort (fun i j => decide (key i ≤ key j)), [0,1]⟩
  let model : Plan := ⟨n,d,order,y,labels.eraseDups,none⟩
  let mut answers := #[]
  for i in [:n] do
    let both := joint n y key (y i) (key i)
    let prior := outside d y order i (y i)
    let group := outside d y (peers field field.order (key i)) i (y i)
    let mut row := [prior.n, prior.hits, group.n, group.hits, (spread d both).toNat]
    for smooth in [some (0 : Rat), some 1, none] do
      let p := {model with smooth}
      let v := TargetCounts.read p field i (y i)
      unless TargetCells.held p field i (y i) == some v do
        throw (IO.userError "counts disagree with moment replay")
      row := row ++ [v.num.toNat, v.den]
    answers := answers.push row
  IO.println answers.toList

-- Challenge the constructive converse on the actual cyclic class deal.
def quota (k offset : Nat) (mask : List Nat) : IO Unit := do
  let n := offset + mask.length + k
  let y := fun i => if i < offset then 0 else if i < offset + mask.length then 1 else 2
  let key := fun i => mask.getD (i-offset) 0
  let rows := Selection.groupRows n y 1
  let group := joint n y key 1 1
  let s := concentrate (fun i => key i == 1) (offset % k)
  let ids := Stratified.ids s n k y
  let guaranteed := decide (capacity rows.length k < group.length)
  unless spread ids group == guaranteed do throw (IO.userError "missing adversarial permutation")
  IO.println s!"[{guaranteed.toNat}, {rows.map ids}]"

def main : IO Unit := do
  let input ← IO.getStdin
  repeat
    let line ← input.getLine
    if line.isEmpty then break
    let some args := line.trimAscii.toString.splitOn |>.mapM String.toNat?
      | throw (IO.userError "bad input")
    match args with
    | 0 :: n :: data => heldPairs n data
    | 1 :: k :: offset :: mask => quota k offset mask
    | [2,t,h,n,N] => IO.println (PriorUnits.save t h n N)
    | _ => throw (IO.userError "unknown comparison")
