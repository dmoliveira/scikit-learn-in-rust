import PlateauRead

open PlateauKnots PlateauRead KnotCurve

-- Read (location, original block height) pairs. Run boundaries precede
-- clipping: adjacent *different* blocks may be stored as one plateau.
def blocks : List Int → List Block → List Block
  | x :: y :: rest, acc =>
    let p : Rat := x
    let h : Rat := y
    match acc with
    | b :: bs =>
      if b.height = h then
        let mid := if b.start = b.stop then [] else b.middle ++ [b.stop]
        blocks rest ({b with middle := mid, stop := p} :: bs)
      else blocks rest (⟨p, [], p, h⟩ :: acc)
    | [] => blocks rest [⟨p, [], p, h⟩]
  | _, acc => acc.reverse

def code : Answer → List Int
  | .value r => [r.num, Int.ofNat r.den]
  | .missing => [0]
  | .reject => []

def main : IO Unit := do
  let input ← IO.getStdin
  repeat
    let line ← input.getLine
    if line.isEmpty then break
    let some (clip :: n :: data) := line.trimAscii.toString.splitOn |>.mapM String.toInt?
      | throw (IO.userError "bad row")
    let f := fun y : Rat => if clip = 0 then y else max 1 (min 2 y)
    let bs := blocks data []
    let raw := expanded f bs
    let saved := stored f bs
    unless pack saved == saved do throw (IO.userError "unstable layout")
    let mut out := #[]
    for mode in [Policy.clip, .nan, .raise] do
      for i in [:n.toNat] do
        let q : Rat := (i : Rat) - 1
        let ans := query mode q saved
        unless ans == query mode q raw do throw (IO.userError "changed reading")
        out := out.push (code ans)
    let points := saved.map fun p => [p.1.num, p.2.num]
    IO.println s!"[{points},{out.toList}]"
