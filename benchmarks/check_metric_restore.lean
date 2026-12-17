import MetricRestore

open CheckpointRead MetricRestore RankBits

def digits (base len code : Nat) :=
  (List.range len).map fun i => code / base^i % base

def nullable (n : Option Nat) := (n.map toString).getD "null"

-- A null token signals failure inside the typed decoder. Negative or
-- nonfinite words fail the subsequent value check instead.
def probes (limit : Nat) : IO Unit := do
  for len in [0:6] do
    for code in [0:4^len] do
      let bad : Bits := if code % 3 == 0 then 0x7ff8000000000000#64 else 0xbff0000000000000#64
      let tokens := (digits 4 len code).map fun i => [some minusZero, some 0, some bad, none][i]!
      let mut frames := #[]
      for cap in [0:5] do
        for low in [0:min cap 1 + 1] do
          for hint in [none, some len, some 0, some limit].eraseDups do
            let t := read (fun x => x.any admit) low cap hint tokens
            let stop := match t.stop with
              | .done => 0
              | .entry => 1
              | .excess => 2
              | .hint => 3
              | .short => 4
            let values := t.values.map fun x => (x.getD 0).toNat
            frames := frames.push s!"[{low},{cap},{nullable hint},{stop},{t.requests},{t.decodes},{values}]"
      let raw := tokens.map fun x => nullable (x.map BitVec.toNat)
      IO.println s!"[{raw},[{String.intercalate "," frames.toList}]]"

def windows (bits : Nat) : IO Unit := do
  for len in [0:4] do
    for code in [0:4^len] do
      let raw := (digits 4 len code).map fun i =>
        [minusZero, 0, 1, 0xbff0000000000000#64][i]!
      let mut frames := #[]
      for w in [0:5] do
        for rank in [0:w+2] do
          for count in [0, 1, 2, 3, 4, 2^bits-1] do
            let n := BitVec.ofNat bits count
            let load := errors none w rank n raw
            let value := if load then (reading w rank raw).map BitVec.toNat else none
            frames := frames.push s!"[{w},{rank},{count},{load},{nullable value}]"
      IO.println s!"[{raw.map BitVec.toNat},[{String.intercalate "," frames.toList}]]"

def tables (limit : Nat) : IO Unit := do
  let emit := fun (ps : Counts) => do
    let mut frames := #[]
    for size in List.range 13 ++ [limit-1, limit] do
      let ranks := ranking none limit size ps
      let bins := calibration (some ps.length) size ps
      frames := frames.push s!"[{size},{ranks},{bins}]"
    IO.println s!"[{ps.map fun (a,b) => [a,b]},[{String.intercalate "," frames.toList}]]"
  for len in [0:4] do
    for code in [0:9^len] do
      emit ((digits 9 len code).map fun i => (i / 3, i % 3))
  -- Near usize::MAX only the ranking fields will be materialized in Rust.
  for ps in [[(limit,0)], [(limit,1)], [(1,0),(0,limit-1)], [(1,0),(0,limit)],
             [(0,limit),(limit,0)], [(limit,limit)]] do
    emit ps

def main (args : List String) : IO Unit := do
  let [kind, width] := args | throw (IO.userError "expected test kind and count width")
  let some bits := width.toNat? | throw (IO.userError "bad count width")
  match kind with
  | "probes" => probes (2^bits - 1)
  | "windows" => windows bits
  | "tables" => tables (2^bits - 1)
  | _ => throw (IO.userError "unknown test kind")
