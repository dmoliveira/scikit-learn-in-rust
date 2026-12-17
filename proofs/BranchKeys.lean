import DeclaredKeys
import KeyStorage
import OrdinalStorage
import TargetEncoding

namespace BranchKeys

open OrdinalStorage

-- Characterize *individual* products or IDs, not a consecutive code
-- range. Integers can have either sign; spacing depends on magnitude.
def shift (p n : Nat) := n.log2 + 1 - p
def fits (p e : Nat) (z : Int) :=
  let s := shift p z.natAbs
  decide (s ≤ e) && (z.natAbs % 2^s == 0)

variable {p e : Nat}

theorem grid_iff (prec : 0 < p) (n : Nat) :
    OnGrid p e n ↔ shift p n ≤ e ∧ 2^(shift p n) ∣ n := by
  constructor
  · rintro ⟨m, t, small, room, rfl⟩
    have need : shift p (m * 2^t) ≤ t := by
      by_cases zero : m * 2^t = 0
      · simp [zero, shift, Nat.sub_eq_zero_of_le prec]
      have upper : m * 2^t < 2^(p+t) := by
        rw [Nat.pow_add]
        exact Nat.mul_lt_mul_of_pos_right small (Nat.pow_pos (by decide))
      have := (Nat.log2_lt zero).mpr upper
      unfold shift
      omega
    exact ⟨Nat.le_trans need room, Nat.dvd_trans (Nat.pow_dvd_pow 2 need) (Nat.dvd_mul_left _ _)⟩
  · rintro ⟨room, ⟨m, eq⟩⟩
    refine ⟨m, shift p n, ?_, room, eq.trans (Nat.mul_comm _ _)⟩
    have upper : n < 2^(p + shift p n) :=
      Nat.lt_of_lt_of_le Nat.lt_log2_self (Nat.pow_le_pow_right (by decide)
        (by unfold shift; omega))
    rw [Nat.pow_add] at upper
    have h : m * 2^(shift p n) = n := (eq.trans (Nat.mul_comm _ _)).symm
    exact Nat.lt_of_mul_lt_mul_right (Nat.lt_of_le_of_lt (Nat.le_of_eq h) upper)

theorem fits_iff (prec : 0 < p) (z : Int) :
    fits p e z ↔ OnGrid p e z.natAbs := by
  simp [fits, grid_iff prec, Nat.dvd_iff_mod_eq_zero]

-- Extrema alone do not certify a block. Even the two closest fitting
-- endpoints around the first gap can be present in a lossy block.
theorem interior_hole (bits : 1 < p) (room : 0 < e) :
    OnGrid p e (2^p) ∧ OnGrid p e (2^p + 2) ∧ ¬OnGrid p e (2^p + 1) := by
  have prec : 0 < p := by omega
  have four := Nat.pow_le_pow_right (by decide : 0 < 2) (show 2 ≤ p by omega)
  have lower : 2^(p+0) ≤ 2^p + 2 := by simp
  have upper : 2^p + 2 < 2^(p+(0+1)) := by rw [Nat.pow_succ]; omega
  have even : 2 ∣ 2^p := by simpa using Nat.pow_dvd_pow 2 prec
  refine ⟨?_, (grid_step room lower upper).mpr (by simpa using Nat.dvd_add even (Nat.dvd_refl 2)),
    first_gap prec room⟩
  simpa [binary] using (binary_prefix prec room (2^p+1)).mpr (Nat.le_refl _) (2^p) (by omega)

-- The scalar cast is abstract; its fixed points must be the grid.
-- In a widening join the *first* conversion decides whether the final
-- reading is exact. Testing the destination precision alone is unsafe.
def GridCast (p e : Nat) (write : Int → Int) :=
  (∀ x, write x = x ↔ OnGrid p e x.natAbs) ∧ ∀ x, OnGrid p e (write x).natAbs

variable {write widen : Int → Int} {q d : Nat}

theorem widened_key (first : GridCast p e write) (second : GridCast q d widen)
    (prec : p ≤ q) (room : e ≤ d) (x : Int) :
    widen (write x) = x ↔ OnGrid p e x.natAbs := by
  obtain ⟨m,t,small,space,value⟩ := first.2 x
  have safe : OnGrid q d (write x).natAbs :=
    ⟨m, t, Nat.lt_of_lt_of_le small (Nat.pow_le_pow_right (by decide) prec),
      Nat.le_trans space room, value⟩
  rw [(second.1 _).mpr safe, first.1]

-- Each block can choose a different intermediate type. The second
-- conversion represents assembly into a single dense or CSR dtype.
theorem weighted_join (bits : 0 < p) (first : GridCast p e write)
    (second : GridCast q d widen) (prec : p ≤ q) (room : e ≤ d)
    (xs : List Int) (weight : Int) :
    xs.map (fun v => widen (write (weight*v))) = xs.map (weight * ·) ↔
      xs.all (fun v => fits p e (weight*v)) := by
  rw [List.map_inj_left, List.all_eq_true]
  simp only [widened_key first second prec room, fits_iff bits]

-- Sufficient to avoid a lookup table for integer queries even when
-- queries use wider types. The bound on the *fitted* integer is strict.
theorem safe_interior (prec : 0 < p) (room : 0 < e) (grid : GridCast p e write)
    (mono : ∀ a b, a ≤ b → write a ≤ write b) {k : Int} (inside : k.natAbs < 2^p)
    (x : Int) : write x = k ↔ x = k := by
  have fixed (v : Int) (bound : v.natAbs ≤ 2^p) : write v = v := by
    apply (grid.1 _).mpr
    simpa [binary] using
      (binary_prefix prec room (2^p+1)).mpr (Nat.le_refl _) v.natAbs (by omega)
  constructor
  · intro hit
    by_cases low : x < k
    · have h := mono x (k-1) (by omega)
      rw [hit, fixed (k-1) (by omega)] at h
      omega
    by_cases high : k < x
    · have h := mono (k+1) x (by omega)
      rw [hit, fixed (k+1) (by omega)] at h
      omega
    omega
  · rintro rfl; exact fixed x (by omega)

-- In the first spacing-two band, an odd integer lies halfway between
-- even integers. Select the neighbor whose significand is even.
def pairs (n : Nat) := if n % 4 = 3 then n + 1 else n / 2 * 2

theorem boundary_alias (bits : 1 < p) :
    pairs (2^p + 1) = 2^p ∧ pairs (2^p) = 2^p := by
  have four : 4 ∣ 2^p := Nat.pow_dvd_pow 2 bits
  have := Nat.mod_eq_zero_of_dvd four
  unfold pairs
  split <;> split <;> omega

section Gather

variable {A : Type}

-- IDs have already been resolved, so input is a total function on
-- positions. Repeated sources and empty branches are allowed.
def gather (plan : List (List Nat)) (input : Nat → A) := plan.map (fun ids => ids.map input)

theorem same_gather (plan : List (List Nat)) (x y : Nat → A) :
    gather plan x = gather plan y ↔ ∀ j ∈ plan.flatten, x j = y j := by
  simp only [gather, List.map_inj_left]
  constructor
  · intro all j hj
    obtain ⟨ids, used, hit⟩ := List.mem_flatten.mp hj
    exact all ids used j hit
  · exact fun all ids used j hit => all j (List.mem_flatten.mpr ⟨ids, used, hit⟩)

-- The number of changed passthrough cells is the sum of their source
-- multiplicities. A collision in a dropped field alone costs nothing.
theorem changed_cells [DecidableEq A] (plan : List (List Nat)) (x y : Nat → A) :
    ((gather plan x).flatten.zip (gather plan y).flatten).countP (fun t => t.1 != t.2) =
      plan.flatten.countP (fun j => x j != y j) := by
  rw [gather, gather, ← List.map_flatten, ← List.map_flatten, List.zip_map]
  generalize plan.flatten = ids
  induction ids with
  | nil => rfl
  | cons i ids ih => simp [List.countP_cons, ih]

-- Fixed-width text, bytes and other scalar tags may be chosen separately
-- after selection. Neighboring branches cannot change a retained key.
theorem stored_gather (plan : List (List Nat)) (x : Nat → KeyStorage.Key)
    (tag : List KeyStorage.Key → Nat) :
    (gather plan x).map (fun block => KeyStorage.store (tag block) block) = gather plan x := by
  simp [KeyStorage.stored_keys]

theorem joined_gather (plan : List (List Nat)) (x : Nat → Int)
    (bits : 0 < p) (first : GridCast p e write) (second : GridCast q d widen)
    (prec : p ≤ q) (room : e ≤ d) :
    gather plan (fun j => widen (write (x j))) = gather plan x ↔
      plan.flatten.all (fun j => fits p e (x j)) := by
  rw [same_gather, List.all_eq_true]
  simp only [widened_key first second prec room, fits_iff bits]

end Gather

section Keys

open IndicatorBlocks ColumnRecovery

-- Compare a key before and after storage. A field warning is reduced
-- across the batch later; here the second output is the per-row miss.
def observation (f : Field Nat) (x : Nat) :=
  (f.bits x, decide (x ∉ f.keys))

theorem same_observation (f : Field Nat) (distinct : f.keys.Nodup) (x y : Nat) :
    observation f x = observation f y ↔ x = y ∨ (x ∉ f.keys ∧ y ∉ f.keys) := by
  constructor
  · intro eq
    have bits := congrArg Prod.fst eq
    have status : x ∈ f.keys ↔ y ∈ f.keys := by
      simpa [observation] using congrArg Prod.snd eq
    by_cases known : x ∈ f.keys
    · have known' := status.mp known
      have decoded := congrArg (inverse f true) bits
      simp only [observation, known_inverse f true known, known_inverse f true known'] at decoded
      exact .inl (Option.some.inj (Option.some.inj decoded))
    · exact .inr ⟨known, fun h => known (status.mpr h)⟩
  · rintro (rfl | ⟨u, v⟩)
    · rfl
    · have eq := (block_collision f distinct x y).mpr (.inr
        ⟨fun h => u (List.mem_of_mem_drop h), fun h => v (List.mem_of_mem_drop h)⟩)
      simp [observation, eq, u, v]

-- An unmasked inverse may be exact *for the converted key*, despite
-- giving a wrong answer for the source. Characterize the false reading.
theorem wrong_reading (f : Field Nat) (distinct : f.keys.Nodup) (x y : Nat) :
    (∃ v, recover f true (f.bits y) = some (some v) ∧ v ≠ x) ↔ y ≠ x ∧ y ∈ f.visible := by
  rw [mask_rule distinct (Or.inl rfl)]
  by_cases visible : y ∈ f.visible <;> simp [visible]

-- Reindex the compact codes by +1. Zero denotes the shared -1 miss
-- and a known key at j has code j+1. Only equality and the miss flag
-- are used for grouping; this does not assume a particular sort order.
def code (keys : List Nat) (x : Nat) :=
  match keys.idxOf? x with
  | none => 0
  | some i => i+1

variable {keys : List Nat}

theorem zero_code (keys : List Nat) (x : Nat) : code keys x = 0 ↔ x ∉ keys := by
  rw [← List.idxOf?_eq_none_iff, code]
  cases keys.idxOf? x <;> simp

theorem code_at (unique : keys.Nodup) (x i : Nat) :
    code keys x = i+1 ↔ keys[i]? = some x := by
  rw [← IndicatorRows.position unique, code]
  cases keys.idxOf? x <;> simp

theorem code_collision (unique : keys.Nodup) (x y : Nat) :
    code keys x = code keys y ↔ x = y ∨ (x ∉ keys ∧ y ∉ keys) := by
  constructor
  · intro same
    cases h : code keys y with
    | zero => exact .inr ⟨(zero_code keys x).mp (same.trans h), (zero_code keys y).mp h⟩
    | succ i =>
      have first := (code_at unique x i).mp (same.trans h)
      exact .inl (Option.some.inj (first.symm.trans ((code_at unique y i).mp h)))
  · rintro (rfl | ⟨u, v⟩)
    · rfl
    · rw [(zero_code keys x).mpr u, (zero_code keys y).mpr v]

theorem code_observation (f : Field Nat) (distinct : f.keys.Nodup) (x y : Nat) :
    code f.keys x = code f.keys y ↔ observation f x = observation f y := by
  rw [code_collision distinct, same_observation f distinct]

-- Compare with ordinal search on the ordinary (non-missing) prefix.
-- This is independent of the physical sorted-index representation.
theorem code_lookup {ids : List Nat} (ready : DeclaredKeys.prepare keys = some ids) (x y : Nat) :
    code keys x = code keys y ↔
      DeclaredKeys.lookup keys ids x = DeclaredKeys.lookup keys ids y := by
  rw [DeclaredKeys.prepared_lookup ready, DeclaredKeys.prepared_lookup ready, code, code]
  cases keys.idxOf? x <;> cases keys.idxOf? y <;> simp

-- The binding actually sends -1 or the zero-based position, not the
-- shifted code. Check all representatives against the numeric grid.
theorem code_budget (bits : 0 < p) (room : 0 < e) (unique : keys.Nodup) :
    (∀ x, OnGrid p e ((code keys x : Int) - 1).natAbs) ↔ keys.length ≤ 2^p + 1 := by
  rw [← binary_prefix bits room]
  constructor
  · intro safe i hi
    have key := (code_at unique _ i).mpr (List.getElem?_eq_getElem hi)
    simpa [key, binary] using safe keys[i]
  · intro safe x
    cases h : code keys x with
    | zero =>
      have one : OnGrid p e 1 := ⟨1, 0, Nat.one_lt_pow (by omega) (by decide), by omega, by simp⟩
      exact one
    | succ j =>
      have hj := (List.getElem?_eq_some_iff.mp ((code_at unique x j).mp h)).choose
      simpa [binary] using safe j hj

end Keys

section Groups

open TargetEncoding

variable {Y S V : Type} {keys : List Nat} {i : Nat}

def group (key : Nat → Nat) (i : Nat) (rows : List Nat) :=
  rows.filter fun j => key j == key i

-- Casting before grouping cannot lose a true peer, but may add one
-- from another key. This criterion works for any ordered training list.
theorem group_preserved (convert key : Nat → Nat) (i : Nat) (rows : List Nat) :
    group (convert ∘ key) i rows = group key i rows ↔
      ∀ j ∈ rows, convert (key j) = convert (key i) → key j = key i := by
  constructor
  · intro eq j hj same
    have hit : j ∈ group (convert ∘ key) i rows := by simp [group, hj, same]
    rw [eq] at hit
    exact eq_of_beq (List.mem_filter.mp hit).2
  · intro safe
    apply List.filter_congr
    intro j hj
    rw [Bool.eq_iff_iff, beq_iff_eq, beq_iff_eq]
    exact ⟨safe j hj, congrArg convert⟩

theorem extra_peers (convert key : Nat → Nat) (i : Nat) (rows : List Nat) :
    (group (convert ∘ key) i rows).length = (group key i rows).length +
      rows.countP (fun j => key j != key i && convert (key j) == convert (key i)) := by
  induction rows with
  | nil => rfl
  | cons j rows ih =>
    by_cases same : key j = key i
    · simp [group, same] at ih ⊢
      omega
    · by_cases merged : convert (key j) = convert (key i) <;>
        simp [group, same, merged] at ih ⊢ <;> omega

-- Matching every cross-fitted peer list checks only pairs in different
-- folds. The full fitted lookup can still merge two keys in one fold.
theorem fold_groups (convert fold key : Nat → Nat) (rows : List Nat) :
    (∀ i ∈ rows, group (convert ∘ key) i (training fold i rows) =
      group key i (training fold i rows)) ↔
    ∀ i ∈ rows, ∀ j ∈ rows, convert (key j) = convert (key i) →
      key j = key i ∨ fold j = fold i := by
  simp only [group_preserved, training, List.mem_filter, bne_iff_ne]
  grind

theorem known_group (unique : keys.Nodup) (key : Nat → Nat)
    (known : key i ∈ keys) (rows : List Nat) :
    group (code keys ∘ key) i rows = group key i rows := by
  apply (group_preserved _ _ _ _).mpr
  intro j _ eq
  exact ((code_collision unique _ _).mp eq).resolve_right (fun h => h.2 known)

-- The full map uses the prior on both unseen and declared-but-absent
-- levels. The query i need not belong to the fitted batch.
def predict (key : Nat → Nat) (i : Nat) (rows : List Nat) (known : Bool)
    (prior : V) (estimate : List Nat → V) :=
  let peers := group key i rows
  if known && !peers.isEmpty then estimate peers else prior

theorem compact_prediction (unique : keys.Nodup) (key : Nat → Nat) (i : Nat)
    (rows : List Nat) (prior : V) (estimate : List Nat → V) :
    predict (code keys ∘ key) i rows (code keys (key i) != 0) prior estimate =
      predict key i rows (decide (key i ∈ keys)) prior estimate := by
  by_cases known : key i ∈ keys
  · have nonzero : code keys (key i) ≠ 0 := fun h => (zero_code _ _).mp h known
    simp [predict, known_group unique key known, known, nonzero]
  · simp [predict, known, (zero_code _ _).mpr known]

-- Known categories keep the exact ordered group, not merely its size.
-- A shared miss may pool arbitrary unknown keys, but never consults
-- their statistics. No commutativity of the reducer is needed.
theorem compact_encoding (unique : keys.Nodup) (r : Reducer Y S) (fold key : Nat → Nat)
    (rows : List Nat) (ordered : Sorted fold rows) (inside : i ∈ rows)
    (other : ∃ j ∈ rows, fold j ≠ fold i) (y : Nat → Y) (mean : Summary S → V)
    (estimate : Summary S → Summary S → V) :
    encode r fold (code keys ∘ key) i rows y (code keys (key i) != 0) mean estimate =
      encode r fold key i rows y (decide (key i ∈ keys)) mean estimate := by
  by_cases known : key i ∈ keys
  · have same := known_group unique key known rows
    unfold group at same
    have nonzero : code keys (key i) ≠ 0 := fun h => (zero_code _ _).mp h known
    rw [encode, encode, same]
    simp [nonzero, known]
  · obtain ⟨a, ha, _, first⟩ := training_prior r fold (code keys ∘ key) i rows ordered
      inside other y false mean estimate (.inl rfl)
    obtain ⟨b, hb, _, second⟩ := training_prior r fold key i rows ordered
      inside other y false mean estimate (.inl rfl)
    have eq := Option.some.inj (ha.symm.trans hb)
    simp [known, (zero_code _ _).mpr known, first, second, eq]

end Groups

end BranchKeys
