import CategoryPool

namespace CategoryRouting

open CategoryPool
open Baselines (frequencyCode)

variable {bs : List Bool} {i j k n : Nat}

-- A shared code has no literal representative, even when its only
-- member is itself called "infrequent_sklearn". Keys here are positions.
theorem pool_unreadable (bs : List Bool) : original bs (bs.count false) = none := by
  apply Option.eq_none_iff_forall_not_mem.mpr
  intro i hit
  obtain ⟨flag, last⟩ := (original_iff _ _ _).mp hit
  have hi := (List.getElem?_eq_some_iff.mp flag).choose
  rw [(member_code hi).mp last] at flag
  contradiction

theorem literal_code (hi : i < bs.length) :
    original bs (frequencyCode bs i) = if bs[i]? = some false then some i else none := by
  cases flag : bs[i] with
  | false =>
    have h : bs[i]? = some false := by simp [List.getElem?_eq_getElem hi, flag]
    simp [h, retained_at h]
  | true =>
    have h : bs[i]? = some true := by simp [List.getElem?_eq_getElem hi, flag]
    simp [h, (member_code hi).mpr h, pool_unreadable]

-- The manual API accepts an original key and saves a compact code.
-- The same reverse map validates that code on a subsequent load.
def manual (keys ids : List Nat) (bs : List Bool) (x : Nat) :=
  (DeclaredKeys.lookup keys ids x).bind fun i =>
    let k := frequencyCode bs i
    if (original bs k).isSome then some k else none

theorem manual_drop {keys ids : List Nat} (ok : DeclaredKeys.prepare keys = some ids)
    (shape : keys.length = bs.length) (x k : Nat) :
    manual keys ids bs x = some k ↔ ∃ i, keys[i]? = some x ∧ original bs k = some i := by
  rw [manual, Option.bind_eq_some_iff]
  apply exists_congr
  intro i
  rw [DeclaredKeys.lookup_at ok]
  apply and_congr_right
  intro level
  have hi : i < bs.length := shape ▸ (List.getElem?_eq_some_iff.mp level).choose
  simp [literal_code hi, original_iff]

-- A feature contributes either one local address or a blank. Deleting
-- any one compact code shifts precisely the later addresses left by one.
def address (d : Option Nat) (k : Nat) : Option Nat :=
  if d = some k then none else some (k - if d.any (· < k) then 1 else 0)

def expand (d : Option Nat) (j : Nat) := j + if d.any (· ≤ j) then 1 else 0

theorem blank_code (d : Option Nat) (k : Nat) : address d k = none ↔ d = some k := by
  simp [address]

theorem shifted_address (d : Option Nat) (k j : Nat) :
    address d k = some j ↔ expand d j = k := by
  cases d with
  | none => simp [address, expand, eq_comm]
  | some d =>
    simp only [address, expand, Option.any_some, decide_eq_true_eq, Option.some.injEq]
    by_cases eq : d = k
    · rw [ite_eq_left eq]
      split <;> simp <;> omega
    · rw [ite_eq_right eq, Option.some.injEq]
      split <;> split <;> omega

theorem distinct_addresses (d : Option Nat) (k l : Nat) :
    address d k = address d l ↔ k = l := by
  refine ⟨fun eq => ?_, by rintro rfl; rfl⟩
  cases h : address d l with
  | none => exact Option.some.inj (((blank_code d k).mp (eq.trans h)).symm.trans
      ((blank_code d l).mp h))
  | some j =>
    exact ((shifted_address d k j).mp (eq.trans h)).symm.trans ((shifted_address d l j).mp h)

def visible (n : Nat) : Option Nat → List Nat
  | none => List.range n
  | some d => (List.range n).eraseIdx d

theorem block_width (n : Nat) (d : Option Nat) (valid : ∀ k, d = some k → k < n) :
    (visible n d).length = n - if d.isSome then 1 else 0 := by
  cases d with
  | none => simp [visible]
  | some k => simp [visible, List.length_eraseIdx, valid k rfl]

theorem visible_code (d : Option Nat) (j k : Nat) :
    (visible n d)[j]? = some k ↔ k < n ∧ address d k = some j := by
  have read (i : Nat) : (List.range n)[i]? = some k ↔ k < n ∧ i = k := by
    rw [List.getElem?_eq_some_iff]
    simp; omega
  rw [shifted_address]
  cases d with
  | none => simpa [visible, expand] using read j
  | some d =>
    simp only [visible, List.getElem?_eraseIdx, expand, Option.any_some, decide_eq_true_eq]
    split <;> rw [read] <;> split <;> omega

-- For an output naming function on original positions and a separate
-- pool token, the name at an emitted column uses exactly its decoded key.
theorem caption {A : Type} (label : Option Nat → A) (d : Option Nat) (hi : i < bs.length)
    (hit : address d (frequencyCode bs i) = some j) :
    ((visible (width bs) d).map (label ∘ original bs))[j]? =
      some (label (if bs[i]? = some false then some i else none)) := by
  rw [List.getElem?_map, (visible_code d _ _).mpr ⟨code_bound hi, hit⟩]
  simp [literal_code hi]

-- `route` includes the warning policy. A miss can use a shared last
-- code only on this particular field. `none` denotes an unseen query,
-- never a literal null in the vocabulary.
inductive Policy where
  | strict | ignore | route
  deriving DecidableEq

def routes (p : Policy) (bs : List Bool) := decide (p = .route ∧ true ∈ bs)
def maySkip (p : Policy) (bs : List Bool) := decide (p ≠ .strict) && !routes p bs

def emit (p : Policy) (bs : List Bool) (d : Option Nat) : Option Nat → Option Nat
  | some i => address d (frequencyCode bs i)
  | none => if routes p bs then address d (width bs - 1) else none

theorem known_collision (p : Policy) (d : Option Nat) (earlier : i < j) (hj : j < bs.length) :
    emit p bs d (some i) = emit p bs d (some j) ↔
      bs[i]? = some true ∧ bs[j]? = some true := by
  rw [emit, emit, distinct_addresses, Baselines.frequency_pool_collision _ _ _ earlier hj]

private theorem final_code {p : Policy} (yes : routes p bs) : width bs - 1 = bs.count false := by
  simp [width, (of_decide_eq_true yes : p = .route ∧ true ∈ bs).2]

theorem miss_collision (p : Policy) (d : Option Nat) (hi : i < bs.length) :
    emit p bs d (some i) = emit p bs d none ↔
      if routes p bs then bs[i]? = some true else d = some (frequencyCode bs i) := by
  rw [emit, emit]
  split
  · rename_i yes
    rw [distinct_addresses, final_code yes, member_code hi]
  · rw [blank_code]

-- Standalone inverse assumes a baseline on a blank. Partial recovery
-- refuses that assumption if this field can ignore an unseen query.
def read (p : Policy) (bs : List Bool) (d : Option Nat) (assumeBaseline : Bool) :
    Option Nat → Option Nat
  | some j => original bs (expand d j)
  | none => if assumeBaseline || !maySkip p bs then d.bind (original bs) else none

theorem known_read (p : Policy) (bs : List Bool) (d : Option Nat) (assumeBaseline : Bool) (k : Nat) :
    read p bs d assumeBaseline (address d k) =
      if ¬assumeBaseline ∧ maySkip p bs ∧ d = some k then none else original bs k := by
  cases h : address d k with
  | none =>
    rw [(blank_code _ _).mp h]
    cases assumeBaseline <;> cases e : maySkip p bs <;> simp [read, e]
  | some j =>
    have ne : d ≠ some k := by
      intro eq
      rw [(blank_code _ _).mpr eq] at h
      contradiction
    simp [read, ne, (shifted_address _ _ _).mp h]

theorem standalone_read (p : Policy) (d : Option Nat) (hi : i < bs.length) :
    read p bs d true (emit p bs d (some i)) =
      if bs[i]? = some false then some i else none := by
  simp [emit, known_read, literal_code hi]

theorem partial_miss {p : Policy} (allowed : p ≠ .strict) (bs : List Bool) (d : Option Nat) :
    read p bs d false (emit p bs d none) = none := by
  rw [emit]
  split
  · rename_i yes
    simp [known_read, final_code yes, pool_unreadable]
  · rename_i no
    simp [read, maySkip, allowed, no]

-- Pool membership is always treated as loss, even for a singleton
-- pool. For retained positions the only other loss is a possible miss
-- producing the identical block. This includes zero-width fields.
theorem partial_read (p : Policy) (d : Option Nat) (hi : i < bs.length) :
    read p bs d false (emit p bs d (some i)) =
      if bs[i]? = some true ∨ (p ≠ .strict ∧ emit p bs d (some i) = emit p bs d none)
      then none else some i := by
  simp only [miss_collision p d hi]
  rw [emit, known_read, literal_code hi]
  cases flag : bs[i] <;> by_cases h : routes p bs <;>
    simp [maySkip, List.getElem?_eq_getElem hi, flag, h]

theorem sound_literal {p : Policy} {d x : Option Nat} (admitted : x ≠ none ∨ p ≠ .strict)
    (inside : ∀ i, x = some i → i < bs.length)
    (answer : read p bs d false (emit p bs d x) = some j) : x = some j := by
  cases x with
  | none => rw [partial_miss (admitted.resolve_left (by simp))] at answer; contradiction
  | some i =>
    rw [partial_read _ _ (inside _ rfl)] at answer
    split at answer
    · contradiction
    · exact answer

-- Unlike a plain dropped-level block, a grouped block can withhold a
-- reading even when it determines the input. Characterize this exception
-- by the persisted positions, independently of the displayed name.
def Alternative (p : Policy) (bs : List Bool) (d : Option Nat) (i : Nat) :=
  (p ≠ .strict ∧ emit p bs d (some i) = emit p bs d none) ∨
    ∃ j < bs.length, i ≠ j ∧ emit p bs d (some i) = emit p bs d (some j)

theorem singleton_exception (p : Policy) (d : Option Nat) (hi : i < bs.length) :
    read p bs d false (emit p bs d (some i)) = none ∧ ¬Alternative p bs d i ↔
      report bs = [i] ∧ ¬(p ≠ .strict ∧ emit p bs d (some i) = emit p bs d none) := by
  have collide (j : Nat) (hj : j < bs.length) (ne : i ≠ j) :
      emit p bs d (some i) = emit p bs d (some j) ↔ i ∈ report bs ∧ j ∈ report bs := by
    rw [report_member, report_member]
    rcases Nat.lt_or_gt_of_ne ne with lt | gt
    · exact known_collision p d lt hj
    · rw [eq_comm, and_comm]
      exact known_collision p d gt hi
  rw [partial_read _ _ hi, Alternative, not_or]
  simp only [← report_member]
  constructor
  · rintro ⟨lost, no, unique⟩
    have mem : i ∈ report bs := by
      split at lost
      · rename_i h; exact h.resolve_right no
      · contradiction
    refine ⟨?_, no⟩
    have once : (report bs).Nodup := List.nodup_range.sublist List.filter_sublist
    refine List.Perm.eq_of_pairwise (le := (· < ·)) (by intros; omega)
      (List.pairwise_lt_range.filter _) (by simp)
      ((List.perm_ext_iff_of_nodup once (by simp)).mpr ?_)
    intro j
    rw [List.mem_singleton]
    refine ⟨fun hj => ?_, by rintro rfl; exact mem⟩
    have inside := (List.getElem?_eq_some_iff.mp ((report_member _ _).mp hj)).choose
    exact Classical.byContradiction fun ne =>
      unique ⟨j, inside, Ne.symm ne, (collide j inside (Ne.symm ne)).mpr ⟨mem, hj⟩⟩
  · rintro ⟨one, no⟩
    refine ⟨by simp [one], no, ?_⟩
    rintro ⟨j, hj, ne, same⟩
    have mem := ((collide j hj ne).mp same).2
    exact ne (by simpa [one, eq_comm] using mem)

-- Ordinal fields with a fitted missing marker. In a grouped column
-- the missing input bypasses the compact table; bs.length here is a tag
-- for the original marker, not a valid index into that smaller table.
open OrdinalStorage (Code)

def ordinal (bs : List Bool) (missing unknown z : Code) :=
  if true ∈ bs ∧ z = missing then some (bs.length : Int)
  else Baselines.ordinalIndex bs.length missing unknown z

theorem ordinary_index {missing unknown : Code}
    (reserved : ∀ k : Nat, k < width bs → some (k : Int) ≠ missing ∧ some (k : Int) ≠ unknown)
    (hi : i < bs.length) :
    ordinal bs missing unknown (some (frequencyCode bs i : Int)) = some (frequencyCode bs i : Int) := by
  obtain ⟨hm, hu⟩ := reserved _ (code_bound hi)
  simp [ordinal, Baselines.ordinalIndex, hm, hu]

theorem token_boundary (bs : List Bool) (missing unknown : Code) :
    ordinal bs missing unknown missing = some (bs.length : Int) ∧
      ordinal bs missing unknown unknown = none ↔
      unknown ≠ missing ∧ (true ∈ bs ∨ some (bs.length : Int) ≠ unknown) := by
  by_cases same : unknown = missing
  · subst unknown
    simp only [ne_eq, not_true_eq_false, false_and, iff_false]
    rintro ⟨ok, clash⟩
    rw [ok] at clash
    contradiction
  · by_cases pool : true ∈ bs
    · simp [ordinal, Baselines.ordinalIndex, same, pool]
    · by_cases clash : some (bs.length : Int) = unknown
      · subst unknown
        simp [ordinal, Baselines.ordinalIndex, pool]
      · simp [ordinal, Baselines.ordinalIndex, pool, same, clash]

end CategoryRouting
