import Baselines
import BranchLayout

namespace IndicatorBlocks

-- A successful fit saves the ordered keys and whether this field skips
-- its first key. An equality here is equality of category identities.
structure Field (A : Type) where
  keys : List A
  dropFirst : Bool

inductive Policy where
  | full | first | binary
  deriving DecidableEq

variable {A B I : Type}

def fit (mode : Policy) (keys : List A) : Field A :=
  ⟨keys, mode == .first || (mode == .binary && keys.length == 2)⟩

def Field.skip (f : Field A) := if f.dropFirst then 1 else 0
def Field.width (f : Field A) := f.keys.length - f.skip
def Field.visible (f : Field A) := f.keys.drop f.skip

theorem empty_field (mode : Policy) (keys : List A) (nonempty : keys ≠ []) :
    (fit mode keys).width = 0 ↔ mode = .first ∧ keys.length = 1 := by
  have pos := List.length_pos_iff.mpr nonempty
  cases mode <;> simp [fit, Field.width, Field.skip, nonempty]
  · omega
  · split <;> omega

-- The binding supplies the position found by checked lookup. `none`
-- below models an ignored unknown or the omitted first level.
variable [DecidableEq A]

def Field.active (f : Field A) (x : A) : Option Nat :=
  (f.keys.idxOf? x).bind fun k => if f.skip ≤ k then some (k - f.skip) else none

def Field.bits (f : Field A) (x : A) :=
  (List.range f.width).map fun j => f.active x == some j

theorem active_at (f : Field A) (x : A) (j : Nat) :
    f.active x = some j ↔ f.keys.idxOf? x = some (f.skip + j) := by
  unfold Field.active
  cases f.keys.idxOf? x with
  | none => simp
  | some k => simp only [Option.bind_some]; split <;> simp <;> omega

theorem active_key {f : Field A} {x : A} {j : Nat} (hit : f.active x = some j) :
    j < f.width ∧ f.visible[j]? = some x := by
  obtain ⟨bound, key, _⟩ := List.idxOf?_eq_some_iff.mp ((active_at f x j).mp hit)
  exact ⟨by unfold Field.width; omega, by
    rw [Field.visible, List.getElem?_drop, List.getElem?_eq_getElem bound, key]⟩

theorem bit_iff (f : Field A) (x : A) (j : Nat) :
    (f.bits x)[j]? = some true ↔ f.active x = some j := by
  by_cases bound : j < f.width
  · simp [Field.bits, List.getElem?_range bound]
  · rw [List.getElem?_eq_none (by simp [Field.bits]; omega)]
    exact ⟨by simp, fun hit => (bound (active_key hit).1).elim⟩

-- Distinct levels ensure that the shifted lookup agrees with comparing
-- the query directly with each retained category, including at width 0.
theorem visible_bits (f : Field A) (distinct : f.keys.Nodup) (x : A) :
    f.bits x = f.visible.map (fun key => key == x) := by
  have len : f.visible.length = f.width := by simp [Field.visible, Field.width]
  apply List.ext_getElem (by simp [Field.bits, len])
  intro j a b
  have inside : j < f.visible.length := by simpa using b
  rw [List.getElem_map]
  apply Bool.eq_iff_iff.mpr
  rw [← Option.some.injEq, ← List.getElem?_eq_getElem a, bit_iff, beq_iff_eq]
  constructor
  · intro hit
    exact Option.some.inj ((List.getElem?_eq_getElem inside).symm.trans (active_key hit).2)
  · intro eq
    have here := List.getElem?_eq_some_iff.mpr ⟨inside, eq⟩
    rw [Field.visible, List.getElem?_drop] at here
    obtain ⟨bound, key⟩ := List.getElem?_eq_some_iff.mp here
    rw [active_at, List.idxOf?_eq_some_iff]
    refine ⟨bound, key, ?_⟩
    intro k hk same
    have other := List.getElem?_eq_some_iff.mpr ⟨Nat.lt_trans hk bound, same⟩
    exact (Nat.ne_of_lt hk) ((List.Nodup.getElem?_inj (Nat.lt_trans hk bound) distinct).mp
      (other.trans here.symm))

theorem block_collision (f : Field A) (distinct : f.keys.Nodup) (x y : A) :
    f.bits x = f.bits y ↔ x = y ∨ (x ∉ f.visible ∧ y ∉ f.visible) := by
  rw [visible_bits f distinct, visible_bits f distinct, List.map_inj_left]
  constructor
  · intro same
    by_cases eq : x = y
    · exact Or.inl eq
    · exact Or.inr ⟨fun hx => by simpa [eq] using same x hx,
        fun hy => by simpa [Ne.symm eq] using same y hy⟩
  · rintro (rfl | ⟨hx, hy⟩) k hk
    · rfl
    · have a : k ≠ x := by rintro rfl; contradiction
      have b : k ≠ y := by rintro rfl; contradiction
      exact (beq_eq_false_iff_ne.mpr a).trans (beq_eq_false_iff_ne.mpr b).symm

-- An unknown and a known level collide exactly at the fitted baseline.
theorem baseline_iff (f : Field A) (distinct : f.keys.Nodup) {x y : A}
    (known : x ∈ f.keys) (unseen : y ∉ f.keys) :
    f.bits x = f.bits y ↔ f.dropFirst ∧ f.keys.head? = some x := by
  have diff : x ≠ y := by rintro rfl; contradiction
  have other : y ∉ f.visible := fun h => unseen (List.mem_of_mem_drop h)
  rw [block_collision f distinct]
  simp only [diff, false_or, other, not_false_eq_true, and_true]
  obtain ⟨keys, drop⟩ := f
  cases drop <;> cases keys <;> simp [Field.visible, Field.skip] at distinct known ⊢ <;> grind

-- Enumerate the active addresses of a Boolean block. The base is zero
-- for inverse lookups and the fitted cursor for a CSR row.
def positions (base : Nat) (bs : List Bool) :=
  ((bs.zipIdx base).filter Prod.fst).map Prod.snd

private theorem positions_mem (base : Nat) (bs : List Bool) (k : Nat) :
    k ∈ positions base bs ↔ base ≤ k ∧ bs[k-base]? = some true := by
  simp [positions, List.mem_zipIdx_iff_le_and_getElem?_sub]

private theorem singleton {ks : List Nat} (unique : ks.Nodup) (j : Nat)
    (mem : ∀ k, k ∈ ks ↔ k = j) : ks = [j] := by
  cases ks with
  | nil => simpa using mem j
  | cons i rest =>
    have eq := (mem i).mp (by simp)
    have absent := (List.nodup_cons.mp unique).1
    have empty : rest = [] := by
      apply List.eq_nil_iff_forall_not_mem.mpr
      intro k hk
      have same := (mem k).mp (by simp [hk])
      exact absent (by rwa [eq, ← same])
    rw [eq, empty]

theorem block_positions (base : Nat) (f : Field A) (x : A) :
    positions base (f.bits x) = ((f.active x).map (base + ·)).toList := by
  have mem (k : Nat) := (positions_mem base (f.bits x) k).trans
    (and_congr_right fun _ => bit_iff f x (k-base))
  cases hit : f.active x with
  | none =>
    apply List.eq_nil_iff_forall_not_mem.mpr
    intro k
    simp [mem, hit]
  | some j =>
    apply singleton _ (base+j)
    · intro k; simp [mem, hit]; omega
    · have sub : (positions base (f.bits x)).Sublist (List.range' base (f.bits x).length) := by
        rw [← List.zipIdx_map_snd]; exact List.filter_sublist.map _
      exact List.Nodup.sublist sub List.nodup_range'

-- Outer none denotes an error; some none denotes an accepted unknown.
-- Input values are already Boolean, so only width and activity need checks.
def inverse (f : Field A) (ignore : Bool) (bs : List Bool) : Option (Option A) :=
  if bs.length ≠ f.width then none else
  match positions 0 bs with
  | [] => if f.dropFirst || ignore then some (Baselines.oneHotLabel f.keys f.dropFirst none)
          else none
  | [j] => some (Baselines.oneHotLabel f.keys f.dropFirst (some j))
  | _ => none

omit [DecidableEq A] in
theorem inverse_accepts (f : Field A) (ignore : Bool) (bs : List Bool) :
    inverse f ignore bs ≠ none ↔ bs.length = f.width ∧
      ((positions 0 bs).length = 1 ∨ (positions 0 bs = [] ∧ (f.dropFirst ∨ ignore))) := by
  by_cases size : bs.length = f.width
  · cases h : positions 0 bs with
    | nil => cases drop : f.dropFirst <;> simp [inverse, size, h, drop]
    | cons j rest => cases rest <;> simp [inverse, size, h]
  · simp [inverse, size]

theorem known_inverse (f : Field A) (ignore : Bool) {x : A} (known : x ∈ f.keys) :
    inverse f ignore (f.bits x) = some (some x) := by
  have size : (f.bits x).length = f.width := by simp [Field.bits]
  rw [inverse, ite_eq_right (fun ne => ne size), block_positions]
  cases lookup : f.keys.idxOf? x with
  | none => exact (List.idxOf?_eq_none_iff.mp lookup known).elim
  | some k =>
    obtain ⟨bound, key, _⟩ := List.idxOf?_eq_some_iff.mp lookup
    have atKey := List.getElem?_eq_some_iff.mpr ⟨bound, key⟩
    cases drop : f.dropFirst <;> cases k <;>
      simp [Field.active, lookup, Field.skip, drop, Baselines.oneHotLabel,
        List.head?_eq_getElem?, atKey]

theorem unknown_inverse (f : Field A) {x : A} (unseen : x ∉ f.keys) :
    inverse f true (f.bits x) = some (if f.dropFirst then f.keys.head? else none) := by
  have size : (f.bits x).length = f.width := by simp [Field.bits]
  rw [inverse, ite_eq_right (fun ne => ne size), block_positions]
  simp [Field.active, List.idxOf?_eq_none_iff.mpr unseen, Baselines.oneHotLabel]

omit [DecidableEq A] in
theorem singleton_inverse (first : A) (ignore : Bool) :
    inverse (fit .first [first]) ignore [] = some (some first) := by
  simp [inverse, fit, Field.width, Field.skip, positions, Baselines.oneHotLabel]

open BranchLayout

-- Field identifiers supply both the input order and the fitted schema.
-- `blocks` also describes rows with ignored unknowns. `encode` models
-- the actual guard, which still runs for a field with no visible bits.
def sizes (fs : I → Field A) (ids : List I) := ids.map fun i => (fs i).width
def blocks (fs : I → Field A) (x : I → A) (ids : List I) :=
  ids.map fun i => (fs i).bits (x i)
def names (fs : I → Field A) (label : I → A → B) (ids : List I) :=
  ids.map fun i => (fs i).visible.map (label i)

def encode (fs : I → Field A) (x : I → A) (ignore : Bool) : List I → Option (List Bool)
  | [] => some []
  | i :: rest =>
    if ignore ∨ x i ∈ (fs i).keys then
      (encode fs x ignore rest).map ((fs i).bits (x i) ++ ·)
    else none

variable {fs : I → Field A} {ids : List I} {x y : I → A}

omit [DecidableEq A] in
theorem empty_layout (mode : Policy) (keys : I → List A)
    (nonempty : ∀ i ∈ ids, keys i ≠ []) :
    (sizes (fun i => fit mode (keys i)) ids).sum = 0 ↔
      ∀ i ∈ ids, mode = .first ∧ (keys i).length = 1 := by
  induction ids with
  | nil => simp [sizes]
  | cons i ids ih =>
    obtain ⟨first, rest⟩ := List.forall_mem_cons.mp nonempty
    rw [List.forall_mem_cons, ← ih rest, ← empty_field mode (keys i) first]
    simp [sizes]

theorem checked_row (fs : I → Field A) (x : I → A) (ignore : Bool) (ids : List I) (z : List Bool) :
    encode fs x ignore ids = some z ↔ (ignore ∨ ∀ i ∈ ids, x i ∈ (fs i).keys) ∧
      z = (blocks fs x ids).flatten := by
  induction ids generalizing z with
  | nil => simp [encode, blocks, eq_comm]
  | cons i ids ih =>
    rw [encode, List.forall_mem_cons]
    split
    · simp only [Option.map_eq_some_iff, ih, blocks, List.map_cons, List.flatten_cons]
      grind
    · simp; grind

theorem row_collision (distinct : ∀ i ∈ ids, (fs i).keys.Nodup) (x y : I → A) :
    (blocks fs x ids).flatten = (blocks fs y ids).flatten ↔
      ∀ i ∈ ids, x i = y i ∨ (x i ∉ (fs i).visible ∧ y i ∉ (fs i).visible) := by
  induction ids with
  | nil => simp [blocks]
  | cons i ids ih =>
    obtain ⟨first, rest⟩ := List.forall_mem_cons.mp distinct
    rw [List.forall_mem_cons, ← block_collision (fs i) first, ← ih rest]
    simp only [blocks, List.map_cons, List.flatten_cons]
    exact ⟨fun h => List.append_inj h (by simp [Field.bits]), fun h => by rw [h.1, h.2]⟩

theorem data_widths (fs : I → Field A) (x : I → A) (ids : List I) :
    widths (blocks fs x ids) = sizes fs ids := by
  simp [widths, blocks, sizes, Function.comp_def, Field.bits]

omit [DecidableEq A] in
theorem name_widths (fs : I → Field A) (label : I → A → B) (ids : List I) :
    widths (names fs label ids) = sizes fs ids := by
  simp [widths, names, sizes, Function.comp_def, Field.width, Field.visible]

theorem inverse_slice {ignore : Bool} {z : List Bool} {j : Nat} {i : I}
    (success : encode fs x ignore ids = some z) (hit : ids[j]? = some i) :
    inverse (fs i) ignore (portion (sizes fs ids) j z) =
      some (if x i ∈ (fs i).keys then some (x i)
            else if (fs i).dropFirst then (fs i).keys.head? else none) := by
  obtain ⟨ok, rfl⟩ := (checked_row _ _ _ _ _).mp success
  have found : (blocks fs x ids)[j]? = some ((fs i).bits (x i)) := by
    simp [blocks, hit]
  rw [fitted_slice (data_widths _ _ _) found]
  split
  · exact known_inverse _ _ ‹_›
  next unseen =>
    have enabled : ignore := ok.resolve_right (fun h => unseen (h i (List.mem_of_getElem? hit)))
    rw [enabled, unknown_inverse _ unseen]

-- The emitter advances by the fitted width even for an unknown, and
-- adds at most one address to the row for each input feature.
def emit (fs : I → Field A) (x : I → A) : Nat → List I → List Nat
  | _, [] => []
  | base, i :: rest => (((fs i).active (x i)).map (base + ·)).toList ++
      emit fs x (base + (fs i).width) rest

theorem sparse_layout (fs : I → Field A) (x : I → A) (base : Nat) (ids : List I) :
    emit fs x base ids = (sparse id base (blocks fs x ids)).map Prod.snd := by
  induction ids generalizing base with
  | nil => rfl
  | cons i ids ih =>
    have len : ((fs i).bits (x i)).length = (fs i).width := by simp [Field.bits]
    rw [emit, ← block_positions, ih]
    simp only [blocks, List.map_cons, sparse, List.map_append, len]
    rfl

theorem sparse_ordered (fs : I → Field A) (x : I → A) (ids : List I) :
    (emit fs x 0 ids).Sublist (List.range (sizes fs ids).sum) ∧
      (emit fs x 0 ids).length ≤ ids.length := by
  constructor
  · rw [sparse_layout, ← data_widths fs x ids]
    exact sparse_order _ _
  · suffices bound : ∀ base, (emit fs x base ids).length ≤ ids.length from bound 0
    induction ids with
    | nil => simp [emit]
    | cons i ids ih =>
      intro base
      have := ih (base + (fs i).width)
      rw [emit]
      cases (fs i).active (x i) <;> simp <;> omega

theorem sparse_bit (fs : I → Field A) (x : I → A) (ids : List I) (col : Nat) :
    col ∈ emit fs x 0 ids ↔ (blocks fs x ids).flatten[col]? = some true := by
  rw [sparse_layout]
  simp [List.mem_map, sparse_cell]

-- One fitted global address, the same local category in the name and
-- value tables, and the exact CSR emission rule. Names need not be unique.
theorem column_identity (distinct : ∀ i ∈ ids, (fs i).keys.Nodup) (x : I → A)
    (label : I → A → B) {col : Nat} (inside : col < (sizes fs ids).sum) :
    let j := Sampling.block 0 col (sizes fs ids)
    let k := col - start (sizes fs ids) j
    ∃ i key, ids[j]? = some i ∧ (fs i).visible[k]? = some key ∧
      (names fs label ids).flatten[col]? = some (label i key) ∧
      (blocks fs x ids).flatten[col]? = some (key == x i) ∧
      (col ∈ emit fs x 0 ids ↔ key = x i) := by
  intro j k
  obtain ⟨ns, vs, npos, vpos, small, _, name, value⟩ :=
    name_and_value (name_widths fs label ids) (data_widths fs x ids) col inside
  rw [names, List.getElem?_map] at npos
  obtain ⟨i, hit, rfl⟩ := Option.map_eq_some_iff.mp npos
  rw [blocks, List.getElem?_map, hit, Option.map_some, Option.some.injEq] at vpos
  subst vs
  have localKey : k < (fs i).visible.length := by simpa using small
  have found := List.getElem?_eq_getElem localKey
  refine ⟨i, _, hit, found, ?_, ?_, ?_⟩
  · rw [name, List.getElem?_map, found]; rfl
  · rw [value, visible_bits _ (distinct i (List.mem_of_getElem? hit)), List.getElem?_map, found]
    rfl
  · rw [sparse_bit, value, visible_bits _ (distinct i (List.mem_of_getElem? hit)),
      List.getElem?_map, found, Option.map_some, Option.some.injEq, beq_iff_eq]

end IndicatorBlocks
