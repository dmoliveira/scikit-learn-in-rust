import TargetTable
import TargetBlock

namespace TargetCells

open TargetEncoding TargetBlock TargetTable

-- The first sort builds the priors. Each feature then sorts the same
-- rows again, by category first and by (fold, row number) within a tie.
structure Plan where
  n : Nat
  fold : Nat → Nat
  order : List Nat
  y : Nat → Nat
  axis : Labels
  smooth : Option Rat

structure Field where
  key : Nat → Nat
  order : List Nat
  keys : List Nat

def earlier (p : Plan) (i j : Nat) :=
  p.fold i < p.fold j ∨ p.fold i = p.fold j ∧ i < j

structure Valid (p : Plan) (f : Field) : Prop where
  allRows : p.order.Perm (List.range p.n)
  byFold : p.order.Pairwise (earlier p)
  allKeys : f.order.Perm (List.range p.n)
  byKey : f.order.Pairwise fun i j => f.key i < f.key j ∨ f.key i = f.key j ∧ earlier p i j
  sorted : f.keys.Pairwise (· < ·)

def peers (f : Field) (rows : List Nat) (x : Nat) := rows.filter fun i => f.key i == x
def seen (f : Field) := (runs f.key f.order).map Run.key

variable {p : Plan} {f : Field} {x k c label i : Nat}

theorem prior_order (ok : Valid p f) : Sorted p.fold p.order :=
  ok.byFold.imp (by unfold earlier; intros; omega)

theorem key_order (ok : Valid p f) : Sorted f.key f.order :=
  ok.byKey.imp (by intros; omega)

-- Equal multisets would not suffice for a floating reduction. The
-- tie-break by original index gives exactly the same ordered lists.
theorem peer_order (ok : Valid p f) (x : Nat) :
    peers f f.order x = peers f p.order x := by
  have order : (peers f f.order x).Pairwise (earlier p) := by
    apply List.pairwise_filter.mpr
    apply ok.byKey.imp
    intro a b h ha hb
    rw [beq_iff_eq] at ha hb
    exact (h.resolve_left (by omega)).2
  exact (ok.allKeys.trans ok.allRows.symm).filter (fun i => f.key i == x)
    |>.eq_of_pairwise (by unfold earlier; intros; omega) order (ok.byFold.filter _)

theorem seen_order (ok : Valid p f) : (seen f).Pairwise (· < ·) :=
  (fold_runs _ _ (key_order ok)).2.1

theorem seen_iff (ok : Valid p f) (x : Nat) :
    x ∈ seen f ↔ peers f (List.range p.n) x ≠ [] := by
  obtain ⟨flat, _, groups⟩ := fold_runs _ _ (key_order ok)
  constructor
  · intro hit
    obtain ⟨g, hg, rfl⟩ := List.mem_map.mp hit
    obtain ⟨i, hi⟩ := List.exists_mem_of_ne_nil _ (groups g hg).1
    have inside := List.mem_flatMap_of_mem hg hi (f := Run.rows)
    rw [flat] at inside
    exact List.ne_nil_of_mem (a := i) (List.mem_filter.mpr
      ⟨ok.allKeys.mem_iff.mp inside, beq_iff_eq.mpr ((groups g hg).2 i hi)⟩)
  · intro h
    obtain ⟨i, hi⟩ := List.exists_mem_of_ne_nil _ h
    obtain ⟨mem, eq⟩ := List.mem_filter.mp hi
    have inside := ok.allKeys.mem_iff.mpr mem
    rw [← flat] at inside
    obtain ⟨g, hg, member⟩ := List.mem_flatMap.mp inside
    exact List.mem_map.mpr ⟨g, hg, ((groups g hg).2 _ member).symm.trans (eq_of_beq eq)⟩

-- With automatic categories the group number itself is a row address.
-- An explicit vocabulary instead uses search and may have empty rows.
theorem automatic_row (ok : Valid p f) (auto : f.keys = seen f) (hit : (seen f)[k]? = some x) :
    LabelIdentity.lookup f.keys x = some k ∧ peers f (List.range p.n) x ≠ [] := by
  exact ⟨(search_row ok.sorted _ _).mpr (auto ▸ hit), (seen_iff ok x).mp (List.mem_of_getElem? hit)⟩

-- Specification: fit directly on the given original row numbers, using
-- the fixed class vocabulary even when the rows omit a whole class.
def refit (p : Plan) (f : Field) (rows : List Nat) (x label : Nat) :=
  let g := peers f rows x
  if x ∈ f.keys ∧ g ≠ [] then fitted p.smooth (g.map p.y) (rows.map p.y) label
  else freq (rows.map p.y) label

theorem block_refit (p : Plan) (f : Field) (rows : List Nat) (x : Nat) :
    p.axis.map (refit p f rows x) =
      block p.axis ((peers f rows x).map p.y) (rows.map p.y) (decide (x ∈ f.keys)) p.smooth := by
  unfold block
  split
  next h =>
    simp at h
    simp [refit, h.1, h.2]
  next h =>
    have miss : ¬(x ∈ f.keys ∧ peers f rows x ≠ []) := by simpa using h
    simp [refit, miss]

theorem absent_class (p : Plan) (f : Field) (rows : List Nat) (x : Nat)
    (absent : label ∉ rows.map p.y) : refit p f rows x label = 0 := by
  have absent' : label ∉ (peers f rows x).map p.y := by
    intro hit
    obtain ⟨j, hj, rfl⟩ := List.mem_map.mp hit
    exact absent (List.mem_map_of_mem (List.mem_filter.mp hj).1)
  have zero (ys : Labels) (h : label ∉ ys) : freq ys label = 0 := by
    simp [freq, List.count_eq_zero.mpr h, Rat.div_def]
  simp only [refit]
  split
  · cases p.smooth <;>
      simp only [fitted, estimate, bit_mean, zero _ absent, zero _ absent', TargetBlend.blend,
        Rat.div_def, Rat.zero_mul, Rat.add_zero, ite_self]
  · exact zero _ absent

def prior (p : Plan) :=
  p.axis.map fun a => (forward p.fold p.order (bit a ∘ p.y)).data.1

def values (p : Plan) (f : Field) (x : Nat) :=
  p.axis.map fun a => estimate p.smooth
    (forward p.fold (peers f f.order x) (bit a ∘ p.y)) (forward p.fold p.order (bit a ∘ p.y))

def snapshot (p : Plan) (f : Field) :=
  saveTable f.keys (seen f) (prior p) (values p f)

theorem prior_refit (ok : Valid p f) : prior p = p.axis.map (freq ((List.range p.n).map p.y)) := by
  apply List.map_congr_left
  intro a _
  rw [forward_refit (prior_order ok) ok.allRows, ← List.map_map, bit_mean]

theorem values_refit (ok : Valid p f) (x : Nat) :
    values p f x = p.axis.map (fitted p.smooth ((peers f (List.range p.n) x).map p.y)
      ((List.range p.n).map p.y)) := by
  apply List.map_congr_left
  intro a _
  rw [peer_order ok, peers, forward_refit (List.Pairwise.filter _ (prior_order ok)) (ok.allRows.filter _),
    forward_refit (prior_order ok) ok.allRows, ← List.map_map, ← List.map_map]
  rfl

theorem snapshot_shape (ok : Valid p f) (keys : f.keys ≠ []) (axis : p.axis ≠ []) :
    check f.keys p.axis.length (snapshot p f) := by
  simpa only [snapshot, prior, List.length_map] using
    saved_shape ok.sorted keys (seen f) (prior p) (by simp [prior, axis]) (values p f)
      (by simp [values, prior])

-- Lookup in the serialized, row-major payload ends at an original class
-- frequency or estimate. In particular the prior is the full-data one.
theorem full_lookup (ok : Valid p f) (atClass : p.axis[c]? = some label) (x : Nat) :
    query f.keys (snapshot p f) (prior p) x c = some (refit p f (List.range p.n) x label) := by
  have col := (List.getElem?_eq_some_iff.mp atClass).choose
  rw [snapshot, saved_query ok.sorted _ _ _ (by simp [values, prior]) _
    (by simpa [prior] using col), values_refit ok, prior_refit ok]
  simp only [refit, seen_iff ok]
  split <;> rw [List.getElem?_map, atClass] <;> rfl

theorem declared_empty (ok : Valid p f) (atClass : p.axis[c]? = some label)
    (declared : f.keys[k]? = some x) (empty : ∀ i < p.n, f.key i ≠ x) :
    cell (snapshot p f) k c = some (freq ((List.range p.n).map p.y) label) := by
  have noRows : peers f (List.range p.n) x = [] :=
    List.filter_eq_nil_iff.mpr fun i hi => by simpa using empty i (List.mem_range.mp hi)
  rw [← query_hit ok.sorted declared _ (prior p), full_lookup ok atClass]
  simp [refit, noRows]

-- The reverse callback actually sees the category sort, whereas the
-- prior comes from the first, global sort. Keep the two inputs distinct.
def held (p : Plan) (f : Field) (i label : Nat) : Option Rat := do
  let y := bit label ∘ p.y
  let a ← callback exactStats (runs p.fold p.order) y (p.fold i)
  let b ← callback exactStats (runs p.fold (peers f f.order (f.key i))) y (p.fold i)
  return if (LabelIdentity.lookup f.keys (f.key i)).isSome && b.n != 0 then
    estimate p.smooth b a else a.data.1

theorem held_callback (ok : Valid p f) (i label : Nat) :
    held p f i label = encode exactStats p.fold f.key i p.order (bit label ∘ p.y)
      (decide (f.key i ∈ f.keys)) (fun s => s.data.1) (estimate p.smooth) := by
  rw [held, peer_order ok]
  simp [peers, encode, LabelIdentity.checked_lookup ok.sorted]

theorem held_refit (ok : Valid p f) (inside : i < p.n) (label : Nat) :
    held p f i label =
      some (refit p f (training p.fold i (List.range p.n)) (f.key i) label) := by
  rw [held_callback ok, encoding_refit _ _ _ _ _ (prior_order ok) ok.allRows inside]
  simp only [training, refit, peers, Bool.and_eq_true, decide_eq_true_eq, bne_iff_ne,
    ne_eq, List.length_eq_zero_iff, fitted, List.map_map]
  split
  · rfl
  · rw [← List.map_map, bit_mean]

theorem held_zero (ok : Valid p f) (inside : i < p.n)
    (absent : ∀ j < p.n, p.fold j ≠ p.fold i → p.y j ≠ label) :
    held p f i label = some 0 := by
  rw [held_refit ok inside, absent_class]
  simpa [training, List.mem_map] using absent

end TargetCells
