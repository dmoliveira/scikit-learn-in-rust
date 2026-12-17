import HeapStream
import RankBits

namespace RankGuard

open RankBits RollingOrder

-- One receipt, including Rust's error precedence. A rejected receipt
-- need not end the stream; a caller can submit another error afterwards.
inductive Outcome where
  | recorded | invalid | overflow
  deriving DecidableEq

variable {bits w rank : Nat} {n : BitVec bits} {x : Bits} {past raw : List Bits}

def gate (n : BitVec bits) (x : Bits) : Outcome :=
  if admit x then
    if n.uaddOverflow 1#bits then .overflow else .recorded
  else .invalid

def tick {S : Type} (put : S → Nat → S) (s : BitVec bits × S) (x : Bits) :=
  if gate s.1 x = .recorded then (s.1 + 1#bits, put s.2 (encode x)) else s

-- Specification: remove invalid words before spending the remaining
-- count budget. Never truncate the unfiltered input first.
def remaining (n : BitVec bits) := 2^bits - 1 - n.toNat
def kept (n : BitVec bits) (xs : List Bits) := (xs.filter admit).take (remaining n)

theorem invalid (n : BitVec bits) (x : Bits) :
    gate n x = .invalid ↔ admit x = false := by
  cases h : admit x <;> simp [gate, h] <;> split <;> simp

theorem carry (word : 0 < bits) (n : BitVec bits) :
    n.uaddOverflow 1#bits = true ↔ n.toNat = 2^bits - 1 := by
  have := n.isLt
  rw [BitVec.uaddOverflow, decide_eq_true_eq, BitVec.toNat_one word]
  omega

theorem overflow (word : 0 < bits) (n : BitVec bits) (x : Bits) :
    gate n x = .overflow ↔ admit x = true ∧ n.toNat = 2^bits - 1 := by
  cases h : admit x <;> simp [gate, carry word, h]

theorem recorded (word : 0 < bits) (n : BitVec bits) (x : Bits) :
    gate n x = .recorded ↔ admit x = true ∧ n.toNat + 1 < 2^bits := by
  have := n.isLt
  cases h : admit x <;> simp [gate, carry word, h]
  omega

theorem increment (word : 0 < bits) (space : n.toNat + 1 < 2^bits) :
    (n + 1#bits).toNat = n.toNat + 1 := by
  have one := BitVec.toNat_one word
  rw [BitVec.toNat_add_of_lt (by rw [one]; exact space), one]

theorem rejection {S : Type} (put : S → Nat → S) (s : S) (h : gate n x ≠ .recorded) :
    tick put (n, s) x = (n, s) := ite_eq_right h

theorem kept_clean (n : BitVec bits) (xs : List Bits) : Clean (kept n xs) :=
  fun _ hx => (List.mem_filter.mp (List.mem_of_mem_take hx)).2

theorem kept_length (n : BitVec bits) (xs : List Bits) :
    n.toNat + (kept n xs).length = min (n.toNat + (xs.filter admit).length) (2^bits - 1) := by
  have := n.isLt
  rw [kept, List.length_take, remaining]
  omega

theorem skipped (word : 0 < bits) (h : gate n x ≠ .recorded) (xs : List Bits) :
    kept n (x :: xs) = kept n xs := by
  by_cases ok : admit x = true
  · have full : remaining n = 0 := by
      have noRoom : ¬ n.toNat + 1 < 2^bits :=
        fun space => h ((recorded word n x).mpr ⟨ok, space⟩)
      unfold remaining
      omega
    simp [kept, full]
  · rw [kept, List.filter_cons_of_neg ok]; rfl

theorem spent (word : 0 < bits) (h : gate n x = .recorded) (xs : List Bits) :
    kept n (x :: xs) = x :: kept (n + 1#bits) xs := by
  obtain ⟨ok, space⟩ := (recorded word n x).mp h
  have left : remaining n = remaining (n + 1#bits) + 1 := by
    unfold remaining
    rw [increment word space]
    omega
  rw [kept, List.filter_cons_of_pos ok, left, List.take_succ_cons]; rfl

-- Applies to the entire physical index, not only its returned rank.
theorem run {S : Type} (put : S → Nat → S) (word : 0 < bits) (n : BitVec bits)
    (s : S) (xs : List Bits) :
    let out := xs.foldl (tick put) (n, s)
    out.1.toNat = n.toNat + (kept n xs).length ∧
    out.2 = ((kept n xs).map encode).foldl put s := by
  induction xs generalizing s n with
  | nil => simp [kept]
  | cons x xs ih =>
    dsimp only
    rw [List.foldl_cons]
    by_cases h : gate n x = .recorded
    · have update : tick put (n, s) x = (n + 1#bits, put s (encode x)) := ite_eq_left h
      rw [update, spent word h, List.map_cons, List.foldl_cons, List.length_cons]
      obtain ⟨count, state⟩ := ih (n + 1#bits) (put s (encode x))
      rw [count, increment word ((recorded word n x).mp h).2]
      exact ⟨by omega, state⟩
    · rw [rejection put s h, skipped word h]
      exact ih n s

theorem count_after {S : Type} (put : S → Nat → S) (word : 0 < bits) (n : BitVec bits)
    (s : S) (xs : List Bits) :
    (xs.foldl (tick put) (n, s)).1.toNat =
      min (n.toNat + (xs.filter admit).length) (2^bits - 1) :=
  (run put word n s xs).1.trans (kept_length n xs)

-- Window and rank bounds are checked separately by HeapStream.Valid.
def accepts (w : Nat) (n : BitVec bits) (raw : List Bits) :=
  raw.all admit && raw.length == min n.toNat w

theorem checkpoint_iff (w : Nat) (n : BitVec bits) (raw : List Bits) :
    accepts w n raw = true ↔
      ∃ history, Clean history ∧ history.length = n.toNat ∧ suffix w history = raw := by
  simp only [accepts, Bool.and_eq_true, List.all_eq_true, beq_iff_eq]
  constructor
  · rintro ⟨ok, len⟩
    let pad := List.replicate (n.toNat - w) (0 : Bits)
    have size : pad.length = n.toNat - w := List.length_replicate
    have full : (pad ++ raw).length = n.toNat := by rw [List.length_append]; omega
    refine ⟨pad ++ raw, ?_, full, ?_⟩
    · intro x hx
      rcases List.mem_append.mp hx with old | current
      · rw [(List.mem_replicate.mp old).2]; decide
      · exact ok x current
    · rw [suffix, full, ← size, List.drop_left]
  · rintro ⟨history, clean, len, rfl⟩
    refine ⟨fun x hx => clean x (List.mem_of_mem_drop hx), ?_⟩
    rw [suffix, List.length_drop, len]
    omega

-- Compare the count, all chronological words and the optional rank in
-- the original binary64 representation, including both signs of zero.
abbrev Observation := Nat × List Bits × Option Bits

def result (w rank : Nat) (n : BitVec bits) (raw xs : List Bits) : Observation :=
  let accepted := kept n xs
  let history := raw ++ accepted
  (n.toNat + accepted.length, suffix w history, reading w rank history)

def heap (w rank : Nat) (n : BitVec bits) (s : HeapStream.State) (xs : List Bits) : Observation :=
  let out := xs.foldl (tick (HeapStream.step w rank)) (n, s)
  (out.1.toNat, (HeapStream.errors out.2).map decode, (HeapStream.answer w out.2).map decode)

def flat (w rank : Nat) (n : BitVec bits) (s : Keys × Keys) (xs : List Bits) : Observation :=
  let out := xs.foldl (tick (push w)) (n, s)
  (out.1.toNat, out.2.1.map decode, (value w rank out.2).map decode)

theorem history_clean (ok : Clean past) (n : BitVec bits) (xs : List Bits) :
    Clean (past ++ kept n xs) := by
  intro x hx
  exact (List.mem_append.mp hx).elim (ok x) (kept_clean n xs x)

theorem heap_read (word : 0 < bits) (valid : HeapStream.Valid w rank)
    (n : BitVec bits) (ok : Clean past) {s : HeapStream.State}
    (model : HeapStream.Represents w rank (past.map encode) s) (xs : List Bits) :
    heap w rank n s xs = result w rank n past xs := by
  obtain ⟨count, state⟩ := run (HeapStream.step w rank) word n s xs
  have next := HeapStream.continue_stream valid model ((kept n xs).map encode)
  rw [← List.map_append] at next
  unfold heap result
  dsimp only
  rw [count, state, next.suffix, HeapStream.query valid next,
    decode_rank (history_clean ok n xs), ← map_suffix, recover]

theorem flat_read (word : 0 < bits) (valid : HeapStream.Valid w rank)
    (n : BitVec bits) (ok : Clean past) (xs : List Bits) :
    flat w rank n (restored w (past.map encode)) xs = result w rank n past xs := by
  obtain ⟨count, state⟩ := run (push w) word n (restored w (past.map encode)) xs
  have positive := Nat.lt_of_lt_of_le valid.pos valid.inside
  unfold flat result
  dsimp only
  rw [count, state, rolling_rank valid.pos valid.inside, replay positive, ← List.map_append,
    decode_rank (history_clean ok n xs), restored, ← map_suffix, recover]

theorem restart (word : 0 < bits) (valid : HeapStream.Valid w rank)
    (loaded : accepts w n raw = true) (xs : List Bits) :
    let keys := raw.map encode
    heap w rank n (HeapStream.load rank keys) xs = result w rank n raw xs ∧
    flat w rank n (keys, sorted keys) xs = result w rank n raw xs := by
  simp only [accepts, Bool.and_eq_true, List.all_eq_true, beq_iff_eq] at loaded
  have fits : recent w (raw.map encode) = raw.map encode := by
    rw [recent, List.length_map, loaded.2, Nat.sub_eq_zero_of_le (Nat.min_le_right _ _),
      List.drop_zero]
  have large := heap_read word valid n loaded.1 (HeapStream.restored_index valid _) xs
  have small := flat_read word valid n loaded.1 xs
  rw [fits] at large
  rw [restored, fits] at small
  exact ⟨large, small⟩

theorem from_empty (word : 0 < bits) (valid : HeapStream.Valid w rank) (xs : List Bits) :
    heap w rank 0#bits HeapStream.empty xs = result w rank 0#bits [] xs ∧
    flat w rank 0#bits ([], []) xs = result w rank 0#bits [] xs := by
  have ok : Clean [] := by simp [Clean]
  refine ⟨heap_read word valid _ ok (HeapStream.start_stream valid) xs, ?_⟩
  simpa [restored, recent, sorted] using flat_read word valid 0#bits ok xs

-- Saving after any attempted prefix gives an admissible checkpoint.
-- Loading its raw words into either index is observationally equivalent
-- to uninterrupted execution, even if the next request overflows.
theorem save_continue (word : 0 < bits) (valid : HeapStream.Valid w rank)
    (xs later : List Bits) :
    let first := xs.foldl (tick (HeapStream.step w rank)) (0#bits, HeapStream.empty)
    let saved := (HeapStream.errors first.2).map decode
    let keys := saved.map encode
    let expected := result w rank 0#bits [] (xs ++ later)
    accepts w first.1 saved = true ∧
    heap w rank first.1 (HeapStream.load rank keys) later = expected ∧
    flat w rank first.1 (keys, sorted keys) later = expected := by
  let first := xs.foldl (tick (HeapStream.step w rank)) (0#bits, HeapStream.empty)
  let history := kept 0#bits xs
  have ok : Clean history := kept_clean _ _
  have live : HeapStream.Represents w rank (history.map encode) first.2 := by
    rw [show first.2 = _ from (run _ word 0#bits HeapStream.empty xs).2]
    exact HeapStream.from_empty valid _
  have size : first.1.toNat = history.length := by
    simpa [history, first] using (run (HeapStream.step w rank) word 0#bits HeapStream.empty xs).1
  have save : (HeapStream.errors first.2).map decode = suffix w history := by
    rw [live.suffix, ← map_suffix, recover]
  have same : result w rank first.1 history later = result w rank 0#bits [] (xs ++ later) := by
    rw [← heap_read word valid _ ok live, ← (from_empty word valid (xs ++ later)).1]
    unfold heap
    rw [List.foldl_append]
  dsimp only
  rw [save, map_suffix, ← same]
  exact ⟨(checkpoint_iff _ _ _).mpr ⟨history, ok, size.symm, rfl⟩,
    heap_read word valid _ ok (HeapStream.restored_index valid _) later,
    flat_read word valid _ ok later⟩

end RankGuard
