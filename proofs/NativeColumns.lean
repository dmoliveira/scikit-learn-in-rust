import Bounded
import LabelIdentity
import CrossFit

namespace NativeColumns

open Bounded

-- Successful Rayon calls at fixed inputs. Model a Vec push separately
-- from writing an indexed destination; neither operation sorts the values.
variable {A B M W : Type} {w u i j c k : Nat}

def refits (w : Nat) (models : List M) :=
  (evaluate (E := Unit) w (fun acc _ m => acc ++ [m]) [] (models.map Except.ok)).2.1

theorem ordered_refits (positive : 0 < w) (models : List M) :
    refits w models = models := by
  have push (xs : List (M × Nat)) (acc : List M) :
      values (fun out _ m => out ++ [m]) acc xs = acc ++ xs.map Prod.fst := by
    induction xs generalizing acc with
    | nil => simp [values]
    | cons p xs ih =>
      change values (fun out _ m => out ++ [m]) (acc ++ [p.1]) xs = _
      rw [ih]
      simp
  simp only [refits, complete_merge positive, push, List.zipIdx_map_fst, List.nil_append]

-- `transform` makes one entry per member for a given query row. The
-- corresponding dot-product input uses exactly the original weight.
theorem weighted_models (positive : 0 < w) (predict : M → A)
    (models : List M) (weights : List W) (size : weights.length = models.length)
    (member : j < models.length) :
    let terms := ((refits w models).map predict).zip weights
    terms.length = models.length ∧
      terms[j]? = some (predict models[j], weights[j]'(by omega)) := by
  rw [ordered_refits positive]
  intro terms
  have shape : terms.length = models.length := by simp [terms, size]
  refine ⟨shape, ?_⟩
  rw [List.getElem?_eq_getElem (show j < terms.length by omega)]
  simp only [terms, List.getElem_zip, List.getElem_map]

-- Record all writes to a single axis position. A write might itself be
-- a whole path, a score matrix, or the value for a single query row.
def trace (w i : Nat) (read : A → List B) (xs : List A) :=
  (evaluate (E := Unit) w (fun out j v => if i = j then out ++ read v else out)
    [] (xs.map Except.ok)).2.1

theorem indexed_write (positive : 0 < w) (read : A → List B)
    {xs : List A} {v : A} (hit : xs[i]? = some v) :
    trace w i read xs = read v := by
  let put := fun (t : Nat) (out : List B) (j : Nat) (a : A) =>
    if t = j then out ++ read a else out
  have past (ys : List A) (t start : Nat) (lt : t < start) (out : List B) :
      values (put t) out (ys.zipIdx start) = out := by
    induction ys generalizing start with
    | nil => rfl
    | cons a ys ih =>
      rw [List.zipIdx_cons]
      change values _ (put t out start a) _ = _
      rw [show put t out start a = out by simp [put, Nat.ne_of_lt lt], ih _ (by omega)]
  suffices h : ∀ start, values (put (start + i)) [] (xs.zipIdx start) = read v by
    rw [trace, complete_merge positive]
    simpa only [Nat.zero_add] using h 0
  induction xs generalizing i with
  | nil => simp at hit
  | cons a xs ih =>
    intro start
    rw [List.zipIdx_cons]
    change values _ (put (start + i) [] start a) _ = _
    cases i with
    | zero =>
      have same : a = v := Option.some.inj hit
      rw [show put (start + 0) [] start a = read v by simp [put, same]]
      exact past xs start (start+1) (by omega) _
    | succ i =>
      rw [show put (start + (i+1)) [] start a = [] by simp [put],
        show start + (i+1) = start+1+i by omega]
      exact ih hit _

-- Coordinate CV pushes errors ratio by ratio, then consumes the iterator
-- in that same order, filling one column of each penalty matrix per fold.
def unpack : List Nat → List A → Option (List (List A))
  | [], xs => if xs.isEmpty then some [] else none
  | n :: ns, xs =>
    if n ≤ xs.length then (unpack ns (xs.drop n)).map (xs.take n :: ·) else none

theorem penalty_rows (paths : List (List A)) :
    unpack (paths.map List.length) paths.flatten = some paths := by
  induction paths with
  | nil => rfl
  | cons row paths ih =>
    simp [unpack, ih]

theorem path_column (positive : 0 < w) (folds : List (List (List A))) (sizes : List Nat)
    (shape : ∀ paths ∈ folds, paths.map List.length = sizes)
    {paths : List (List A)} (hit : folds[i]? = some paths) :
    trace w i (fun scores => [unpack sizes scores]) (folds.map List.flatten) = [some paths] := by
  have packed : (folds.map List.flatten)[i]? = some paths.flatten := by simp [hit]
  rw [indexed_write positive _ packed, ← shape paths (List.mem_of_getElem? hit), penalty_rows]

-- At a positive block width, the half-open slice used by the indexed
-- merge selects precisely the member given by the quotient.
theorem slice_owner (width : 0 < k) (col j : Nat) :
    j * k ≤ col ∧ col < (j+1) * k ↔ col / k = j := by
  rw [← Nat.le_div_iff_mul_le width, ← Nat.div_lt_iff_lt_mul width]
  omega

-- Track one query row. Widths w (full-data fits) and u (queries) are
-- independent of each other and of the number k of columns per member.
def cell (w u k col : Nat) (models : List M) (predict : M → Nat → A) :=
  trace u (col / k) (fun block => [block (col % k)]) ((refits w models).map predict)

theorem stack_inference (fit : 0 < w) (query : 0 < u)
    {models : List M} {m : M} (member : models[j]? = some m) (column : c < k)
    (predict : M → Nat → A) :
    cell w u k (j*k+c) models predict = [predict m c] := by
  have bound : 0 < k := by omega
  rw [cell, ordered_refits fit, Nat.mul_comm j k, Nat.mul_add_div bound, Nat.div_eq_of_lt column,
    Nat.add_zero, Nat.mul_add_mod, Nat.mod_eq_of_lt column]
  exact indexed_write query _ (v := predict m) (by simp [member])

-- The values can be different. The training and query writes must name
-- the same member and local column for either training schedule.
theorem stack_address (fit : 0 < w) (query : 0 < u)
    {plan : Nat → CrossFit.Fold} {count row f : Nat} (held : CrossFit.HeldOut plan count row f)
    {models : List M} {m : M} (member : models[j]? = some m) (column : c < k)
    (blocks : Nat → Nat → List (Nat → A)) (shape : (blocks j f).length = (plan f).test.length)
    (predict : M → Nat → A) :
    ∃ r : Nat, ∃ v : Nat → A, (plan f).test[r]? = some row ∧ (blocks j f)[r]? = some v ∧
      (∀ order, CrossFit.writes order models.length count k row (j*k+c) plan blocks = [v c]) ∧
      cell w u k (j*k+c) models predict = [predict m c] := by
  obtain ⟨bound, _⟩ := List.getElem?_eq_some_iff.mp member
  obtain ⟨_, r, v, localRow, block, writes⟩ := CrossFit.out_of_fold held bound column blocks shape
  exact ⟨r, v, localRow, block, writes, stack_inference fit query member column predict⟩

-- Both stages return a vector. The final one retains the original labels;
-- only the intermediate feature matrix uses their positions.
def checked (n : Nat) (valid : A → Bool) (xs : List A) :=
  if xs.length ≠ n then none else if xs.all valid then some xs else none

theorem response_domain (n : Nat) (valid : A → Bool) (xs : List A) :
    checked n valid xs = if xs.length = n ∧ ∀ a ∈ xs, valid a = true then some xs else none := by
  by_cases length : xs.length = n <;> simp [checked, length]

open ClassColumns LabelIdentity

theorem final_classes {keys : List Nat} (ordered : keys.Pairwise (· < ·)) (n : Nat)
    (ys : List Nat) :
    checked n (fun y => (lookup keys y).isSome) ys =
      if ys.length = n ∧ ∀ y ∈ ys, y ∈ keys then some ys else none := by
  simp [response_domain, checked_lookup ordered]

def hot (keys : List Nat) (y c : Nat) := decide (slot keys y = c)

theorem one_hot_cell (fit : 0 < w) (query : 0 < u)
    {keys : List Nat} (ordered : keys.Pairwise (· < ·)) {key : Nat} (atKey : keys[c]? = some key)
    {models : List M} {m : M} (member : models[j]? = some m)
    (vote : M → Nat) (known : vote m ∈ keys) :
    cell w u keys.length (j*keys.length+c) models (fun a => hot keys (vote a)) =
      [decide (vote m = key)] := by
  have column := (List.getElem?_eq_some_iff.mp atKey).choose
  rw [stack_inference fit query member column]
  have eq : slot keys (vote m) = c ↔ vote m = key := by
    rw [← ordered_slot ordered atKey, slot_identity ordered known (List.mem_of_getElem? atKey)]
  simp only [hot, eq]

end NativeColumns
