import DeclaredKeys
import WindowGrid

namespace TargetTable

-- A feature's native vocabulary is in increasing order. For Python
-- declarations in any other order the keys here are compact positions.
-- Track a complete row of class values per group; the values themselves
-- can be arbitrary, including bit patterns from a floating-point fit.
open LabelIdentity (lookup checked_lookup)

variable {A : Type} {keys seen : List Nat} {x k c w : Nat}

theorem search_row (sorted : keys.Pairwise (· < ·)) (x k : Nat) :
    lookup keys x = some k ↔ keys[k]? = some x := by
  rw [checked_lookup sorted, IndicatorRows.position (sorted.imp Nat.ne_of_lt)]

def put (keys : List Nat) (value : Nat → A) (acc : List A) (x : Nat) :=
  match lookup keys x with
  | some i => acc.set i (value x)
  | none => acc

def table (keys seen : List Nat) (prior : A) (value : Nat → A) :=
  seen.foldl (put keys value) (List.replicate keys.length prior)

private theorem same_length (keys seen : List Nat) (value : Nat → A) (acc : List A) :
    (seen.foldl (put keys value) acc).length = acc.length := by
  induction seen generalizing acc with
  | nil => rfl
  | cons a tail ih =>
    rw [List.foldl_cons, ih, put]
    split <;> simp

theorem table_height (keys seen : List Nat) (prior : A) (value : Nat → A) :
    (table keys seen prior value).length = keys.length := by
  simp [table, same_length]

theorem group_write (sorted : keys.Pairwise (· < ·)) (atKey : keys[k]? = some x)
    (value : Nat → A) (acc : List A) (size : acc.length = keys.length) (y : Nat) :
    (put keys value acc y)[k]? = if y = x then some (value x) else acc[k]? := by
  by_cases eq : y = x
  · have inside := (List.getElem?_eq_some_iff.mp atKey).choose
    subst y
    rw [put, (search_row sorted x k).mpr atKey, ite_eq_left rfl]
    exact List.getElem?_set_self (by omega)
  rw [ite_eq_right eq, put]
  split
  next i hit =>
    apply List.getElem?_set_ne
    rintro rfl
    exact eq (Option.some.inj (((search_row sorted _ _).mp hit).symm.trans atKey))
  · rfl

-- This also covers a declared row that is never visited, and any
-- number of out-of-vocabulary groups that have no place in the table.
theorem table_row (sorted : keys.Pairwise (· < ·)) (atKey : keys[k]? = some x)
    (seen : List Nat) (prior : A) (value : Nat → A) :
    (table keys seen prior value)[k]? = some (if x ∈ seen then value x else prior) := by
  have scan (acc : List A) (size : acc.length = keys.length) :
      (seen.foldl (put keys value) acc)[k]? =
        if x ∈ seen then some (value x) else acc[k]? := by
    induction seen generalizing acc with
    | nil => simp
    | cons y seen ih =>
      rw [List.foldl_cons, ih _ (by simpa using (same_length keys [y] value acc).trans size),
        group_write sorted atKey value acc size]
      by_cases h : x ∈ seen <;> by_cases eq : y = x <;> simp [h, eq, Ne.symm]
  have inside := (List.getElem?_eq_some_iff.mp atKey).choose
  rw [table, scan _ (List.length_replicate ..), List.getElem?_replicate, ite_eq_left inside]
  split <;> rfl

theorem table_order (sorted : keys.Pairwise (· < ·)) (seen : List Nat)
    (prior : A) (value : Nat → A) :
    table keys seen prior value = keys.map fun x => if x ∈ seen then value x else prior := by
  apply List.ext_getElem?
  intro k
  rw [List.getElem?_map]
  cases hit : keys[k]? with
  | none =>
    exact List.getElem?_eq_none (by rw [table_height]; exact List.getElem?_eq_none_iff.mp hit)
  | some x => exact table_row sorted hit seen prior value

theorem same_training_keys (sorted : keys.Pairwise (· < ·)) {other : List Nat}
    (same : ∀ x ∈ keys, x ∈ seen ↔ x ∈ other) (prior : A) (value : Nat → A) :
    table keys seen prior value = table keys other prior value := by
  rw [table_order sorted, table_order sorted]
  exact List.map_congr_left fun x hx => by simp only [same x hx]

-- One decoded ndarray payload, before indexing it as a matrix. Axis
-- and length checks are separate from the serializer and scalar checks.
structure Saved (A : Type) where
  height : Nat
  width : Nat
  data : List A

def save (width : Nat) (rows : List (List A)) : Saved A :=
  ⟨rows.length, width, rows.flatten⟩

def check (keys : List Nat) (width : Nat) (s : Saved A) :=
  !keys.isEmpty && DeclaredKeys.increasing keys && width != 0 &&
    s.height == keys.length && s.width == width && s.data.length == s.height * s.width

variable {s t : Saved A}

theorem checked_shape (keys : List Nat) (w : Nat) (s : Saved A) :
    check keys w s ↔ keys ≠ [] ∧ keys.Pairwise (· < ·) ∧ 0 < w ∧
      s.height = keys.length ∧ s.width = w ∧ s.data.length = keys.length * w := by
  simp only [check, Bool.and_eq_true, Bool.not_eq_true', List.isEmpty_eq_false_iff,
    DeclaredKeys.adjacent_check, bne_iff_ne, beq_iff_eq]
  grind

def saveTable (keys seen : List Nat) (prior : List A) (value : Nat → List A) :=
  save prior.length (table keys seen prior value)

theorem saved_shape (sorted : keys.Pairwise (· < ·)) (nonempty : keys ≠ [])
    (seen : List Nat) (prior : List A) (positive : prior ≠ []) (value : Nat → List A)
    (shape : ∀ x ∈ seen, (value x).length = prior.length) :
    check keys prior.length (saveTable keys seen prior value) := by
  rw [checked_shape, saveTable, table_order sorted]
  refine ⟨nonempty, sorted, List.length_pos_iff.mpr positive, List.length_map _, rfl, ?_⟩
  rw [save, List.length_flatten, List.map_map]
  have eq : (fun x => List.length (if x ∈ seen then value x else prior)) =
      fun _ => prior.length := by
    funext x
    split
    · exact shape x ‹_›
    · rfl
  simp only [Function.comp_def, eq, List.map_const', List.sum_replicate_nat]

def cell (s : Saved A) (k c : Nat) := s.data[k * s.width + c]?

-- Read a class column across category rows, as the Python reports do.
def column (s : Saved A) (c : Nat) := (List.range s.height).map (fun k => cell s k c)

theorem column_at (ok : check keys w s) (row : k < keys.length) (col : c < w) :
    ∃ a, (column s c)[k]? = some (some a) ∧ cell s k c = some a := by
  obtain ⟨_, _, _, height, width, size⟩ := (checked_shape _ _ _).mp ok
  have room : k * s.width + c < s.data.length := by
    rw [size, width]
    exact (WindowGrid.address row col).1
  rw [column, List.getElem?_map, height, List.getElem?_range row, Option.map_some]
  exact ⟨_, congrArg some (List.getElem?_eq_getElem room), List.getElem?_eq_getElem room⟩

-- The same concatenation rule also lays out entire feature blocks.
theorem in_block {B : Type} {xs : List B} {a : B} (make : B → List A)
    (size : ∀ v, (make v).length = w) (hit : xs[k]? = some a) (inside : c < w) :
    (xs.flatMap make)[k*w+c]? = (make a)[c]? := by
  induction xs generalizing k with
  | nil => simp at hit
  | cons b xs ih =>
    rw [List.flatMap_cons]
    cases k with
    | zero =>
      have eq : b = a := Option.some.inj hit
      rw [Nat.zero_mul, Nat.zero_add, List.getElem?_append_left (by rw [size]; exact inside), eq]
    | succ k =>
      rw [Nat.succ_mul, List.getElem?_append_right (by rw [size]; omega), size,
        show k*w + w + c - w = k*w + c by omega]
      exact ih hit

theorem saved_cell (sorted : keys.Pairwise (· < ·)) (atKey : keys[k]? = some x)
    (seen : List Nat) (prior : List A) (value : Nat → List A)
    (shape : ∀ x ∈ seen, (value x).length = prior.length) (col : c < prior.length) :
    cell (saveTable keys seen prior value) k c =
      (if x ∈ seen then value x else prior)[c]? := by
  simp only [saveTable, table_order sorted, cell, save, ← List.flatMap_def]
  exact in_block (fun x => if x ∈ seen then value x else prior)
    (by intro a; split; exact shape a ‹_›; rfl) atKey col

def query (keys : List Nat) (s : Saved A) (prior : List A) (x c : Nat) :=
  match lookup keys x with
  | none => prior[c]?
  | some k => cell s k c

theorem query_hit (sorted : keys.Pairwise (· < ·)) (atKey : keys[k]? = some x)
    (s : Saved A) (prior : List A) (c : Nat) :
    query keys s prior x c = cell s k c := by
  rw [query, (search_row sorted _ _).mpr atKey]

theorem query_miss (sorted : keys.Pairwise (· < ·)) (miss : x ∉ keys)
    (s : Saved A) (prior : List A) (c : Nat) :
    query keys s prior x c = prior[c]? := by
  rw [query, checked_lookup sorted, List.idxOf?_eq_none_iff.mpr miss]

theorem saved_query (sorted : keys.Pairwise (· < ·)) (seen : List Nat)
    (prior : List A) (value : Nat → List A) (shape : ∀ x ∈ seen, (value x).length = prior.length)
    (x : Nat) (col : c < prior.length) :
    query keys (saveTable keys seen prior value) prior x c =
      (if x ∈ keys ∧ x ∈ seen then value x else prior)[c]? := by
  by_cases known : x ∈ keys
  · obtain ⟨k, hit⟩ := List.mem_iff_getElem?.mp known
    rw [query_hit sorted hit, saved_cell sorted hit seen prior value shape col]
    simp [known]
  · rw [query_miss sorted known]
    simp [known]

-- At fixed keys and class width, checking all known rows and a single
-- miss detects every change of a decoded table or prior. A training-only
-- probe could skip both a declared empty row and the fallback branch.
theorem complete_probe (left : check keys w s) (right : check keys w t)
    {p q : List A} (hp : p.length = w) (hq : q.length = w) (miss : x ∉ keys) :
    (∀ y ∈ x :: keys, ∀ i < w, query keys s p y i = query keys t q y i) ↔ s = t ∧ p = q := by
  obtain ⟨_, sorted, _, hs, ws, ds⟩ := (checked_shape _ _ _).mp left
  obtain ⟨_, _, _, ht, wt, dt⟩ := (checked_shape _ _ _).mp right
  refine ⟨fun same => ?_, by rintro ⟨rfl, rfl⟩; intros; rfl⟩
  have prior : p = q := by
    apply List.ext_getElem (hp.trans hq.symm)
    intro i a b
    have eq := same x List.mem_cons_self i (by omega)
    rwa [query_miss sorted miss, query_miss sorted miss, List.getElem?_eq_getElem a,
      List.getElem?_eq_getElem b, Option.some.injEq] at eq
  have data : s.data = t.data := by
    apply List.ext_getElem (ds.trans dt.symm)
    intro i a b
    obtain ⟨inside, offset⟩ := WindowGrid.split_inside (ds ▸ a : i < keys.length * w)
    obtain ⟨row, col⟩ := (PathWinners.grid_positions ..).mp inside
    have key := List.getElem?_eq_getElem row
    have eq := same _ (List.mem_cons_of_mem x (List.mem_of_getElem? key)) _ col
    unfold WindowGrid.offset at offset
    rwa [query_hit sorted key, query_hit sorted key, cell, cell, ws, wt, offset,
      List.getElem?_eq_getElem a, List.getElem?_eq_getElem b, Option.some.injEq] at eq
  exact ⟨by cases s; cases t; simp_all, prior⟩

end TargetTable
