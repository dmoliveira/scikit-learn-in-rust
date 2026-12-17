import RankGuard

open RankBits RankGuard RollingOrder

-- Exercise every exponent with both signs, including the boundary of
-- the quiet-NaN bit. Follow with known good and bad words even after
-- saturation so validation precedence remains observable.
def attempts (e : Nat) : List Bits :=
  let pairs := [0, 2^52-1, 1, 2^51, 2^51-1].flatMap fun f =>
    let x := BitVec.ofNat 64 (e * 2^52 + f)
    [x, x ||| minusZero]
  pairs ++ [minusZero, 0, 1, 0x7fefffffffffffff#64, minusZero, 1, 0,
    0x8000000000000001#64, 0x7ff0000000000000#64]

def trace {bits : Nat} (n : BitVec bits) (rank : Nat) (raw xs : List Bits) : IO Unit := do
  let w := 4
  unless accepts w n raw do throw (IO.userError "invalid initial checkpoint")
  let keys := raw.map encode
  let mut large := (n, HeapStream.load rank keys)
  let mut small := (n, keys, sorted keys)
  let mut previous := minusZero
  let mut frames := #[]
  for x in xs do
    let outcome := match gate large.1 x with
      | .recorded => 0
      | .invalid => 1
      | .overflow => 2
    large := tick (HeapStream.step w rank) large x
    small := tick (push w) small x
    let (count, tail, answer) := result w rank n raw (xs.take (frames.size + 1))
    let expected := (count, tail, answer)
    unless heap w rank large.1 large.2 [] == expected && flat w rank small.1 small.2 [] == expected do
      throw (IO.userError "indexes disagree with bit-level suffix")
    let v := (answer.map fun a => toString a.toNat).getD "null"
    let row := s!"[{x.toNat},{before previous x},{outcome},{count},{v},{tail.map BitVec.toNat}]"
    frames := frames.push row
    previous := x
  IO.println s!"[{rank},{n.toNat},{raw.map BitVec.toNat},[{String.intercalate "," frames.toList}]]"

def main (args : List String) : IO Unit := do
  let [width] := args | throw (IO.userError "expected the native usize bit width")
  let some bits := width.toNat? | throw (IO.userError "invalid width")
  for e in [0:2048] do
    let rank := e % 4 + 1
    let xs := attempts e
    trace 0#bits rank [] xs
    trace (BitVec.ofNat bits (2^bits - 1 - e%7)) rank [minusZero, 0x7fefffffffffffff#64, 1, 0] xs
