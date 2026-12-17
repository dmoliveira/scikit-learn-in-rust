import Selection

namespace KeyStorage

-- A word is a sequence of bytes or Unicode code points. A fixed-width
-- slot has room for the whole word, but its reader strips final zeros.
abbrev Word := List Nat
def readWord (xs : Word) := (xs.reverse.dropWhile (· == 0)).reverse

theorem padded_word (xs : Word) (n : Nat) :
    readWord (xs ++ List.replicate n 0) = readWord xs := by
  simp [readWord]

private theorem suffix (xs : Word) : ∃ n, xs = readWord xs ++ List.replicate n 0 := by
  have front (ys : Word) : ∃ n, ys = List.replicate n 0 ++ ys.dropWhile (· == 0) := by
    induction ys with
    | nil => exact ⟨0, rfl⟩
    | cons y ys ih =>
      by_cases zero : y = 0
      · obtain ⟨n, eq⟩ := ih
        exact ⟨n+1, by simp [zero, List.replicate_succ]; exact eq⟩
      · exact ⟨0, by simp [zero]⟩
  obtain ⟨n, eq⟩ := front xs.reverse
  exact ⟨n, by simpa [readWord] using congrArg List.reverse eq⟩

theorem padding_collision (a b : Word) :
    readWord a = readWord b ↔
      ∃ core : Word, ∃ m n, a = core ++ List.replicate m 0 ∧ b = core ++ List.replicate n 0 := by
  constructor
  · intro same
    obtain ⟨m, ha⟩ := suffix a
    obtain ⟨n, hb⟩ := suffix b
    exact ⟨_, m, n, ha, by rw [same]; exact hb⟩
  · rintro ⟨core, m, n, rfl, rfl⟩
    rw [padded_word, padded_word]

theorem fixed_word (xs : Word) : readWord xs = xs ↔ xs.getLast? ≠ some 0 := by
  rw [readWord, List.reverse_eq_iff, List.getLast?_eq_head?_reverse]
  cases xs.reverse with
  | nil => simp
  | cons x tail =>
    by_cases h : x = 0
    · have shorter : tail.dropWhile (· == 0) ≠ x :: tail := by
        have le := (List.dropWhile_sublist (l := tail) (· == 0)).length_le
        intro eq
        rw [eq, List.length_cons] at le
        omega
      simp [h] at shorter ⊢
      exact shorter
    · simp [h]

-- Distinct raw labels can become true positives. Count the exact
-- excess on any paired rows, including differences in either direction.
def hits (pairs : List (Word × Word)) := pairs.countP (fun p => p.1 == p.2)
def hidden (pairs : List (Word × Word)) :=
  pairs.countP fun p => p.1 != p.2 && readWord p.1 == readWord p.2

theorem padded_hits (ys ps : List Word) :
    hits ((ys.map readWord).zip (ps.map readWord)) =
      hits (ys.zip ps) + hidden (ys.zip ps) := by
  rw [List.zip_map]
  generalize ys.zip ps = pairs
  unfold hits hidden
  induction pairs with
  | nil => rfl
  | cons pair rest ih =>
    obtain ⟨a, b⟩ := pair
    by_cases same : a = b
    · simp [same, ih, Nat.add_right_comm]
    · by_cases equal : readWord a = readWord b <;>
        simp [same, equal, ih, Nat.add_assoc]

-- A tag distinguishes text, bytes and other types even for identical
-- spellings. Only a tag for fixed-width text or bytes is proposed here.
structure Key where
  kind : Nat
  word : Word
  deriving DecidableEq

def cast (tag : Nat) (k : Key) : Key := ⟨tag, readWord k.word⟩
def fits (tag : Nat) (k : Key) := k.kind == tag && k.word.getLast? != some 0
def store (tag : Nat) (xs : List Key) :=
  if xs.all (fits tag) then xs.map (cast tag) else xs

theorem fixed_vocabulary (tag : Nat) (keys : List Key) :
    keys.map (cast tag) = keys ↔ keys.all (fits tag) := by
  have point (k : Key) : cast tag k = k ↔ fits tag k := by
    obtain ⟨kind, word⟩ := k
    simp [cast, fits, fixed_word, eq_comm (a := tag) (b := kind)]
  induction keys with
  | nil => simp
  | cons k ks ih => simp [point, ih]

theorem stored_keys (tag : Nat) (xs : List Key) : store tag xs = xs := by
  unfold store
  split
  · exact (fixed_vocabulary _ _).mpr ‹_›
  · rfl

-- Training and query storage can differ. A single unsafe key in either
-- batch is sufficient to require preserving the source objects there.
theorem key_roundtrip (fit query : Nat) (keys labels : List Key) :
    (((store query labels).mapM (store fit keys).idxOf?).bind fun ids =>
      ids.mapM fun i => (store fit keys)[i]?) =
        if ∀ x ∈ labels, x ∈ keys then some labels else none := by
  rw [stored_keys, stored_keys]
  exact Selection.label_roundtrip keys labels

end KeyStorage
