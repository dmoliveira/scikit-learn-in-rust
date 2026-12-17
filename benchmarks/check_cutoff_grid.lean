import CallbackMean

open KnotCurve CutoffGrid

def ratio (v : Rat) := [v.num, Int.ofNat v.den]

-- The small tables can repeat coordinates with different scores. Test
-- both tails, exact matches and every intervening half step.
def knots (raw : List Int) : IO Unit := do
  let (xs, ys) := raw.splitAt (raw.length / 2)
  let ps : List Point := (xs.map Rat.ofInt).zip (ys.map Rat.ofInt)
  let first :: rest := ps | throw (IO.userError "empty table")
  let queries := grid id (-1) 5 6
  let mut frames := #[]
  for q in queries do
    let v := read q ps
    unless v == scan q first rest do throw (IO.userError "search differs from scan")
    frames := frames.push (Int.ofNat (upper q ps) :: ratio v)
  IO.println s!"{frames.toList}"

-- Each holdout contains four rows. The two lists give independently
-- counted hits at their local cutoffs, in the original fold order.
def pair (raw : List Int) : IO Unit := do
  let a :: b :: c :: d :: hits := raw | throw (IO.userError "missing fold ranges")
  let n := hits.length / 2
  let (xs, ys) := hits.splitAt n
  let make := fun (l h : Int) (zs : List Int) =>
    (grid id l h (n-1)).zip (zs.map fun z : Int => (z : Rat)/4)
  let tables := [make a b xs, make c d ys]
  let common := grid id (min a c) (max b d) (n-1)
  let means := common.map fun q => FoldMeans.mean (tables.map (read q))
  let best := FoldMeans.scan (means.getD · 0) 0 (List.range' 1 (n-1))
  IO.println s!"[{common.map ratio},{means.map ratio},{best}]"

def callback (raw : List Int) : IO Unit := do
  let words := raw.map fun v => BitVec.ofNat 64 v.toNat
  unless words.all RankBits.finite do throw (IO.userError "nonfinite callback")
  let scores := words.map CallbackMean.value
  let exact := CallbackMean.result CallbackMean.unit scores
  unless exact == FoldMeans.mean scores do throw (IO.userError "inexact reduction")
  IO.println s!"{ratio exact}"

def main : IO Unit := do
  let input ← IO.getStdin
  repeat
    let line ← input.getLine
    if line.isEmpty then break
    let some (mode :: raw) := line.trimAscii.toString.splitOn |>.mapM String.toInt?
      | throw (IO.userError "bad row")
    match mode with
    | 0 => knots raw
    | 1 => pair raw
    | 2 => callback raw
    | _ => throw (IO.userError "bad mode")
