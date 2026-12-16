import LabelIdentity
import CrossFit

namespace OutputColumns

open ClassColumns LabelIdentity

-- The outer list is in target order. A callback has supplied a vector
-- for one target; a second column or a scalar is rejected at the boundary.
-- The arbitrary fill value below is never used by a successful assembly.
variable {α β : Type} {n k i j : Nat}

abbrev Width (k : Nat) (rows : List (List α)) := ∀ r ∈ rows, r.length = k

def readAt (fill : α) (i : Nat) (v : List α) := v[i]?.getD fill

def rowsOf (n : Nat) (fill : α) (cols : List (List α)) :=
  (List.range n).map fun i => cols.map (readAt fill i)

def assemble (n : Nat) (fill : α) (cols : List (List α)) :=
  if Width n cols then some (rowsOf n fill cols) else none

variable {cols out : List (List α)} {fill : α}

theorem output_shape (done : assemble n fill cols = some out) :
    out.length = n ∧ Width cols.length out ∧ Width n cols := by
  unfold assemble at done
  split at done
  · cases done
    refine ⟨by simp [rowsOf], ?_, by assumption⟩
    simp [rowsOf, Width]
  · contradiction

-- Includes the one-row case: a predictor cannot supply a singleton
-- and have assignment broadcast that value to multiple query rows.
theorem rejected_output (n : Nat) (fill : α) (cols : List (List α)) :
    assemble n fill cols = none ↔ ∃ v ∈ cols, v.length ≠ n := by
  simp [assemble, Width]

theorem output_entry (done : assemble n fill cols = some out) (row : i < n)
    {v : List α} (col : cols[j]? = some v) :
    (out[i]?.bind fun r => r[j]?) = v[i]? := by
  have height := (output_shape done).2.2 _ (List.mem_of_getElem? col)
  rw [assemble, ite_eq_left (output_shape done).2.2] at done
  cases done
  simp [rowsOf, List.getElem?_range row, col, readAt,
    List.getElem?_eq_getElem (show i < v.length by omega)]

-- `run` includes the separate fit at fixed X, configuration and seed,
-- followed by prediction on a fixed query. Other targets cannot change
-- the recovered vector, even if other models have different label sets.
theorem independent_output (run : List β → List α) (targets : List (List β))
    (done : assemble n fill (targets.map run) = some out)
    {target : List β} (col : targets[j]? = some target) (unused : α) :
    out.map (readAt unused j) = run target := by
  have atCol : (targets.map run)[j]? = some (run target) := by simp [col]
  obtain ⟨height, _, sizes⟩ := output_shape done
  have size := sizes _ (List.mem_of_getElem? atCol)
  apply List.ext_getElem
  · simp [height, size]
  intro i hi hv
  rw [List.getElem_map, readAt]
  have cell := output_entry done (i := i) (by omega) atCol
  rw [List.getElem?_eq_getElem (show i < out.length by simpa using hi),
    Option.bind_some, List.getElem?_eq_getElem hv] at cell
  rw [cell]
  rfl

-- The first list of a pair is a target's own sorted vocabulary. Different
-- targets can use unrelated numeric keys, including for identical slots.
abbrev Block := List Nat × List Nat

def report (n : Nat) (p : Block) :=
  if p.2.length = n then (encode p.1 p.2).bind fun ids => ids.mapM fun id => p.1[id]?
  else none

abbrev Accepted (n : Nat) (p : Block) :=
  p.2.length = n ∧ ∀ x ∈ p.2, x ∈ p.1

theorem label_output (n : Nat) (p : Block) (ordered : p.1.Pairwise (· < ·)) :
    report n p = if Accepted n p then some p.2 else none := by
  rw [report, batch_roundtrip ordered]
  by_cases right : p.2.length = n <;> simp [Accepted, right]

theorem label_outputs (n : Nat) (pairs : List Block)
    (ordered : ∀ p ∈ pairs, p.1.Pairwise (· < ·)) :
    pairs.mapM (report n) =
      if ∀ p ∈ pairs, Accepted n p then some (pairs.map Prod.snd) else none := by
  induction pairs with
  | nil => simp
  | cons p ps ih =>
    obtain ⟨first, rest⟩ := List.forall_mem_cons.mp ordered
    rw [List.mapM_cons, label_output n p first, ih rest]
    by_cases one : Accepted n p
    · rw [ite_eq_left one]
      by_cases others : ∀ q ∈ ps, Accepted n q
      · rw [ite_eq_left others, ite_eq_left (List.forall_mem_cons.mpr ⟨one, others⟩)]
        rfl
      · rw [ite_eq_right others, ite_eq_right (fun h => others (List.forall_mem_cons.mp h).2)]
        rfl
    · rw [ite_eq_right one, ite_eq_right (fun h => one (List.forall_mem_cons.mp h).1)]
      rfl

-- For a given query row, select numeric feature values only if they all
-- round-trip. Numbers below name distinct stored values, not their sizes.
-- A failing conversion anywhere in the vocabulary switches the entire
-- target to class slots. No test of the current query subset is involved.
def feature (keys : List Nat) (cast : Nat → Nat) (back : Nat → Option Nat) (x : Nat) :=
  if ∀ a ∈ keys, back (cast a) = some a then cast x else slot keys x

theorem feature_identity {keys : List Nat} (ordered : keys.Pairwise (· < ·))
    (cast : Nat → Nat) (back : Nat → Option Nat) {a b : Nat}
    (ha : a ∈ keys) (hb : b ∈ keys) :
    feature keys cast back a = feature keys cast back b ↔ a = b := by
  unfold feature
  split
  · rename_i faithful
    refine ⟨fun h => ?_, congrArg cast⟩
    have eq := congrArg back h
    rwa [faithful _ ha, faithful _ hb, Option.some.injEq] at eq
  · exact slot_identity ordered ha hb

-- One row of an actual chain trace. `labels j` records what the model
-- produced on the design it received (or the true training label).
def feedback (keys : Nat → List Nat) (cast : Nat → Nat) (back : Nat → Option Nat)
    (labels : Nat → Nat) (j : Nat) := feature (keys j) cast back (labels j)

private theorem design (values : Nat → Nat) (x prior : List Nat) :
    prior.foldl (CrossFit.extend fun j _ => values j) x = x ++ prior.map values := by
  induction prior generalizing x with
  | nil => simp
  | cons j js ih => simp [ih, CrossFit.extend]

theorem chain_readout (order : List Nat) (perm : order.Perm (List.range k)) (valid : j < k)
    (x : List Nat) (keys : Nat → List Nat) (cast : Nat → Nat) (back : Nat → Option Nat)
    (labels : Nat → Nat) :
    let feed := feedback keys cast back labels
    ∃ prior later, order = prior ++ j :: later ∧ j ∉ prior ∧
      CrossFit.chainWrites (fun t _ => feed t) (fun _ t z => (labels t, z)) j order 0 x =
        [(labels j, x ++ prior.map feed)] := by
  intro feed
  obtain ⟨prior, later, eq, missing, _, _, write⟩ :=
    CrossFit.chain_prefix (β := Nat × List Nat) k j order perm valid x (fun t _ => feed t)
  refine ⟨prior, later, eq, missing, ?_⟩
  rw [write, design]

-- At fixed input, order and vocabularies, exactly the same preceding
-- labels are necessary and sufficient to reproduce the training design.
theorem chain_design (x prior : List Nat) (keys : Nat → List Nat)
    (cast : Nat → Nat) (back : Nat → Option Nat) (train query : Nat → Nat)
    (ordered : ∀ j ∈ prior, (keys j).Pairwise (· < ·))
    (known : ∀ j ∈ prior, train j ∈ keys j ∧ query j ∈ keys j) :
    x ++ prior.map (feedback keys cast back train) =
      x ++ prior.map (feedback keys cast back query) ↔ ∀ j ∈ prior, train j = query j := by
  have cancel (a b : List Nat) : x ++ a = x ++ b ↔ a = b :=
    ⟨List.append_cancel_left, congrArg (x ++ ·)⟩
  rw [cancel, List.map_inj_left]
  exact forall_congr' fun j => forall_congr' fun h =>
    feature_identity (ordered j h) cast back (known j h).1 (known j h).2

-- Subset accuracy uses an integer numerator and denominator. Validate
-- both dimensions before zipping: a shorter side must not be truncated.
abbrev Shape (n k : Nat) (ys : List (List Nat)) := ys.length = n ∧ Width k ys

def score (n k : Nat) (ys ps : List (List Nat)) :=
  if 0 < n ∧ 0 < k ∧ Shape n k ys ∧ Shape n k ps then
    some ((ys.zip ps).countP (fun r => r.1 == r.2), n)
  else none

variable {ys ps : List (List Nat)}

theorem score_shape (n k : Nat) (ys ps : List (List Nat)) :
    (score n k ys ps).isSome = true ↔ 0 < n ∧ 0 < k ∧ Shape n k ys ∧ Shape n k ps := by
  unfold score
  split
  · exact iff_of_true rfl (by assumption)
  · exact iff_of_false (by decide) (by assumption)

theorem full_score (rows : 0 < n) (wide : 0 < k)
    (actual : Shape n k ys) (predicted : Shape n k ps) :
    score n k ys ps = some (n, n) ↔ ys = ps := by
  rw [score, ite_eq_left ⟨rows, wide, actual, predicted⟩, Option.some.injEq,
    Prod.mk.injEq, eq_self, and_true]
  have len : (ys.zip ps).length = n := by simp [actual.1, predicted.1]
  rw [← len, List.countP_eq_length]
  constructor
  · intro all
    apply List.ext_getElem (actual.1.trans predicted.1.symm)
    intro i hi _
    have h : i < (ys.zip ps).length := by rw [len, ← actual.1]; exact hi
    simpa [List.getElem_zip] using all _ (List.getElem_mem h)
  · rintro rfl p hp
    obtain ⟨i, hi, rfl⟩ := List.mem_iff_getElem.mp hp
    simp

-- Compare assembled rows with a separate scan over output IDs. Each
-- incorrect row loses one hit, regardless of how many columns differ.
theorem column_hits (rows : 0 < n) (wide : 0 < k) (a b : Nat → List Nat)
    (lengths : ∀ j < k, (a j).length = n ∧ (b j).length = n) (fill : Nat) :
    score n k (rowsOf n fill ((List.range k).map a)) (rowsOf n fill ((List.range k).map b)) =
      some ((List.range n).countP (fun i =>
        (List.range k).all fun j => (a j)[i]? == (b j)[i]?), n) := by
  have shape (v : Nat → List Nat) : Shape n k (rowsOf n fill ((List.range k).map v)) := by
    simp [Shape, Width, rowsOf]
  rw [score, ite_eq_left ⟨rows, wide, shape a, shape b⟩, rowsOf, rowsOf,
    List.zip_map', List.countP_map]
  congr 2
  apply List.countP_congr
  intro i hi
  simp only [Function.comp_apply, beq_iff_eq, List.map_map, List.map_inj_left, List.all_eq_true]
  apply forall_congr'
  intro j
  apply forall_congr'
  intro hj
  obtain ⟨ha, hb⟩ := lengths j (List.mem_range.mp hj)
  have inside := List.mem_range.mp hi
  simp [readAt, List.getElem?_eq_getElem (show i < (a j).length by omega),
    List.getElem?_eq_getElem (show i < (b j).length by omega)]

abbrev Known (keys : Nat → List Nat) (ys : List (List Nat)) :=
  ∀ r ∈ ys, ∀ j (h : j < r.length), r[j] ∈ keys j

def recode (keys : Nat → List Nat) (row : List Nat) :=
  row.mapIdx fun j => slot (keys j)

theorem subset_coding (keys : Nat → List Nat) (ordered : ∀ j, (keys j).Pairwise (· < ·))
    (actual : Known keys ys) (predicted : Known keys ps) (n k : Nat) :
    score n k (ys.map (recode keys)) (ps.map (recode keys)) = score n k ys ps := by
  have shape (rs : List (List Nat)) : Shape n k (rs.map (recode keys)) ↔ Shape n k rs := by
    simp [Shape, Width, recode]
  simp only [score, shape, List.zip_map, List.countP_map]
  congr 3
  apply List.countP_congr
  rintro ⟨a, b⟩ row
  obtain ⟨ha, hb⟩ := List.of_mem_zip row
  simp only [Function.comp_apply, Prod.map, beq_iff_eq]
  constructor
  · intro same
    have length := congrArg List.length same
    simp only [recode, List.length_mapIdx] at length
    apply List.ext_getElem length
    intro j ja jb
    apply (slot_identity (ordered j) (actual a ha j ja) (predicted b hb j jb)).mp
    have eq := congrArg (fun r => r[j]?) same
    simpa [recode, List.getElem?_eq_getElem ja, List.getElem?_eq_getElem jb] using eq
  · rintro rfl
    rfl

end OutputColumns
