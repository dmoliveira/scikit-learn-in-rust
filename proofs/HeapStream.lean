import HeapUpdate

namespace HeapStream

open HeapBoundary HeapRepair HeapWrites HeapUpdate RollingOrder

-- Each accepted error is a key in total_cmp order. `values` is physical
-- ring order, not the chronological sequence in the specification.
structure State where
  values : Keys
  oldest : Nat
  index : Tables

def empty : State := ⟨[], 0, ⟨id, id⟩⟩
def errors (s : State) := chronological s.values s.oldest
def key (xs : Keys) : Map := fun i => xs[i]?.getD 0
def answer (w : Nat) (s : State) :=
  if s.values.length = w then s.values[s.index.slots 0]? else none

def step (w rank : Nat) (s : State) (x : Nat) : State :=
  if s.values.length < w then
    let v := s.values ++ [x]
    ⟨v, s.oldest, update rank v.length (key v) s.values.length s.index⟩
  else
    let v := s.values.set s.oldest x
    let next := if s.oldest + 1 = w then 0 else s.oldest + 1
    ⟨v, next, update rank v.length (key v) s.oldest s.index⟩

structure Valid (w rank : Nat) : Prop where
  pos : 0 < rank
  inside : rank ≤ w
  limit : w ≤ 65536

structure Represents (w rank : Nat) (past : Keys) (s : State) : Prop where
  cursor : s.oldest < w
  growing : s.values.length < w → s.oldest = 0
  suffix : errors s = recent w past
  indexed : Indexed w rank s.values.length (key s.values) s.index

variable {w rank i n : Nat} {s : State} {past xs : Keys}

theorem key_at (hi : i < xs.length) : key xs i = xs[i] := by
  simp [key, List.getElem?_eq_getElem hi]

theorem physical (xs : Keys) : view xs.length (key xs) = xs := by
  apply List.ext_getElem (by simp [view])
  intro i hi hj
  simp only [view, List.getElem_map, List.getElem_range]
  exact key_at hj

theorem rotation (s : State) : s.values.Perm (errors s) := by
  have split := (List.take_append_drop s.oldest s.values).symm
  exact (List.Perm.of_eq split).trans List.perm_append_comm

theorem occupancy (ok : Represents w rank past s) :
    s.values.length = min past.length w := by
  rw [(rotation s).length_eq, ok.suffix, recent_length]

-- The write really replaces the chronological head. Decompose the ring
-- at any in-bounds cursor, including the last physical slot.
theorem overwrite (hi : i < xs.length) (x : Nat) :
    chronological (xs.set i x) (if i+1 = xs.length then 0 else i+1) =
      recent xs.length (chronological xs i ++ [x]) := by
  have left : (xs.take i).length = i := by simp [Nat.min_eq_left (Nat.le_of_lt hi)]
  have split : xs.take i ++ xs[i] :: xs.drop (i+1) = xs := by
    rw [← List.drop_eq_getElem_cons hi, List.take_append_drop]
  have write := ring_write (xs.take i) (xs.drop (i+1)) xs[i] x
  dsimp only at write
  rw [left, split] at write
  have trim : (chronological xs i ++ [x]).length - xs.length = 1 := by
    simp only [chronological, List.length_append, List.length_drop, List.length_take,
      List.length_singleton]
    omega
  rw [write, recent, trim, chronological, List.drop_eq_getElem_cons hi]
  rfl

theorem start_stream (valid : Valid w rank) : Represents w rank [] empty := by
  have positive := Nat.lt_of_lt_of_le valid.pos valid.inside
  exact ⟨positive, fun _ => rfl, by simp [errors, empty, chronological, recent], initial _ _ _⟩

theorem append_slot (valid : Valid w rank) (ok : Represents w rank past s)
    (room : s.values.length < w) (x : Nat) :
    Represents w rank (past ++ [x]) (step w rank s x) := by
  rw [step, ite_eq_left room]
  have atStart := ok.growing room
  have keep : recent w past = s.values := by
    rw [← ok.suffix, errors, atStart]
    simp [chronological]
  refine ⟨ok.cursor, fun _ => atStart, ?_, ?_⟩
  · rw [← recent_append w past [x], keep]
    simp [errors, atStart, chronological, recent, Nat.sub_eq_zero_of_le room]
  · apply updated valid.limit valid.pos ok.indexed
    · simp; omega
    · exact .inr ⟨by simp, rfl⟩
    · intro k hk _
      simp only [key, List.getElem?_append_left hk]

theorem replace_slot (valid : Valid w rank) (ok : Represents w rank past s)
    (full : s.values.length = w) (x : Nat) :
    Represents w rank (past ++ [x]) (step w rank s x) := by
  rw [step, ite_eq_right (by omega)]
  have inside : s.oldest < s.values.length := full ▸ ok.cursor
  refine ⟨?_, ?_, ?_, ?_⟩
  · dsimp only
    split <;> omega
  · simp [full]
  · rw [← recent_append w past [x], ← ok.suffix, ← full]
    exact overwrite inside x
  · apply updated valid.limit valid.pos ok.indexed
    · simp [full]
    · exact .inl ⟨List.length_set, inside⟩
    · intro k _ ne
      simp only [key, List.getElem?_set_ne (Ne.symm ne)]

theorem advance (valid : Valid w rank) (ok : Represents w rank past s) (x : Nat) :
    Represents w rank (past ++ [x]) (step w rank s x) := by
  by_cases room : s.values.length < w
  · exact append_slot valid ok room x
  · have := occupancy ok
    exact replace_slot valid ok (by omega) x

theorem continue_stream (valid : Valid w rank) (ok : Represents w rank past s) (more : Keys) :
    Represents w rank (past ++ more) (more.foldl (step w rank) s) := by
  induction more generalizing past s with
  | nil => simpa
  | cons x more ih =>
    simpa using ih (advance valid ok x)

theorem from_empty (valid : Valid w rank) (past : Keys) :
    Represents w rank past (past.foldl (step w rank) empty) := by
  simpa using continue_stream valid (start_stream valid) past

theorem full_rank (valid : Valid w rank) (ok : Represents w rank past s)
    (full : s.values.length = w) :
    (sorted (recent w past))[rank-1]? = s.values[s.index.slots 0]? := by
  have size : rank + (s.values.length-rank) = s.values.length := by
    have := valid.inside
    omega
  have split : Layout w rank (s.values.length-rank) (key s.values) s.index := by
    have halves := ok.indexed.2
    rw [Nat.min_eq_left (by have := valid.inside; omega)] at halves
    exact ⟨by rw [size]; exact ok.indexed.1, halves⟩
  have perm : (view (rank + (s.values.length-rank)) (key s.values)).Perm (recent w past) := by
    rw [size, physical, ← ok.suffix]
    exact rotation s
  have root := live_slot ok.indexed.1 (i := 0) (by have := ok.cursor; omega)
  rw [root_rank split valid.pos perm, key_at root, List.getElem?_eq_getElem root]

theorem query (valid : Valid w rank) (ok : Represents w rank past s) :
    answer w s =
      if w ≤ past.length then (sorted (recent w past))[rank-1]? else none := by
  have := occupancy ok
  unfold answer
  split
  next full => rw [ite_eq_left (by omega), full_rank valid ok full]
  next => rw [ite_eq_right (by omega)]

-- A whole stream, including the growing prefixes, with no assumptions on
-- the intermediate heap orders, slot IDs, crossing decisions or sifts.
theorem stream_rank (valid : Valid w rank) (past : Keys) :
    let s := past.foldl (step w rank) empty
    errors s = recent w past ∧ answer w s =
      if w ≤ past.length then (sorted (recent w past))[rank-1]? else none :=
  ⟨(from_empty valid past).suffix, query valid (from_empty valid past)⟩

-- The loader has the complete raw sequence available. Each update can
-- see only the prefix ending at the slot currently being inserted.
def rebuild (rank : Nat) (raw : Keys) (n : Nat) : Tables :=
  (List.range n).foldl (fun a i => update rank (i+1) (key (raw.take (i+1))) i a) ⟨id, id⟩

def load (rank : Nat) (raw : Keys) : State := ⟨raw, 0, rebuild rank raw raw.length⟩

theorem prefix_index (valid : Valid w rank) (fits : xs.length ≤ w) (endAt : n ≤ xs.length) :
    Indexed w rank n (key (xs.take n)) (rebuild rank xs n) := by
  induction n with
  | zero => exact initial _ _ _
  | succ n ih =>
    rw [rebuild, List.range_succ, List.foldl_append, List.foldl_cons, List.foldl_nil]
    apply updated valid.limit valid.pos (ih (by omega)) (by omega) (.inr ⟨rfl, rfl⟩)
    intro k hk _
    simp only [key, List.getElem?_take_of_lt hk, List.getElem?_take_of_lt (show k < n+1 by omega)]

theorem restored_index (valid : Valid w rank) (past : Keys) :
    Represents w rank past (load rank (recent w past)) := by
  have positive := Nat.lt_of_lt_of_le valid.pos valid.inside
  have fits : (recent w past).length ≤ w := by rw [recent_length]; omega
  refine ⟨positive, fun _ => rfl, by simp [errors, load, chronological], ?_⟩
  simpa only [List.take_length, load] using prefix_index valid fits (Nat.le_refl _)

-- With admitted keys and valid parameters the count check is exact:
-- a forgotten prefix of the declared length can always be supplied.
theorem checkpoint_iff (w count : Nat) (raw : Keys) :
    raw.length = min count w ↔ ∃ past, past.length = count ∧ recent w past = raw := by
  constructor
  · intro size
    refine ⟨List.replicate (count-w) 0 ++ raw, ?_, ?_⟩
    · simp only [List.length_append, List.length_replicate]; omega
    · have len : (List.replicate (count-w) 0 ++ raw).length - w =
          (List.replicate (count-w) 0).length := by
        simp only [List.length_append, List.length_replicate]
        omega
      rw [recent, len, List.drop_left]
  · rintro ⟨past, rfl, rfl⟩
    exact recent_length _ _

def observe (w : Nat) (s : State) := (errors s, answer w s)

theorem restart (valid : Valid w rank) (past more : Keys) :
    let live := past.foldl (step w rank) empty
    let saved := load rank (errors live)
    observe w (more.foldl (step w rank) saved) =
      observe w ((past ++ more).foldl (step w rank) empty) := by
  dsimp only
  rw [(from_empty valid past).suffix]
  have resumed := continue_stream valid (restored_index valid past) more
  have original := from_empty valid (past ++ more)
  rw [observe, observe, resumed.suffix, original.suffix, query valid resumed, query valid original]

-- Both indexes agree at every future observation after loading any
-- structurally valid checkpoint, even though their internal layouts differ.
theorem indexes_agree (valid : Valid w rank) (count : Nat) (size : xs.length = min count w)
    (more : Keys) :
    observe w (more.foldl (step w rank) (load rank xs)) =
      let small := more.foldl (push w) (xs, sorted xs)
      (small.1, value w rank small) := by
  obtain ⟨past, _, rfl⟩ := (checkpoint_iff w count xs).mp size
  have resumed := continue_stream valid (restored_index valid past) more
  rw [observe, resumed.suffix, query valid resumed]
  have positive := Nat.lt_of_lt_of_le valid.pos valid.inside
  rw [show (recent w past, sorted (recent w past)) = restored w past from rfl,
    replay positive]
  rw [← rolling_rank valid.pos valid.inside past more, replay positive]
  rfl

end HeapStream
