import Sparse
import NativeColumns

namespace IndexedTraining

-- Fix the ordered row lists after validation. Indices may jump across
-- gaps or go backwards. Every local axis starts at zero.
variable {X Y W V P S L A : Type}

-- Dense packing transposes one tile at a time. Read a whole slice only
-- when every requested ID is the corresponding offset from the first.
def tile (read : Nat → X) (ids : List Nat) :=
  let start := ids.headD 0
  if ids = List.range' start ids.length then
    (List.range ids.length).map fun k => read (start+k)
  else ids.map read

theorem tile_rows (read : Nat → X) (ids : List Nat) :
    tile read ids = ids.map read := by
  unfold tile
  dsimp only
  split
  next run =>
    conv => rhs; rw [run]
    rw [List.range'_eq_map_range, List.map_map]
    rfl
  · rfl

def dense (x : Nat → Nat → X) (tiles : List (List Nat)) (j : Nat) :=
  tiles.flatMap (tile (fun i => x i j))

theorem dense_column (x : Nat → Nat → X) {ids : List Nat}
    (tiles : List (List Nat)) (layout : tiles.flatten = ids) (j : Nat) :
    dense x tiles j = (ids.map x).map (fun row => row j) := by
  subst ids
  induction tiles with
  | nil => rfl
  | cons rows tail ih =>
    simp only [dense, List.flatMap_cons, List.flatten_cons, List.map_append, tile_rows] at ih ⊢
    simp only [ih, List.map_map, Function.comp_def]

-- X and Y have different tile widths. Index the original weight vector
-- before normalizing, so the local scale may inspect precisely these rows.
theorem training_triples (x : Nat → Nat → X) (y : Nat → Nat → Y) (w : Nat → W)
    {features targets : List (List Nat)} {ids : List Nat}
    (fx : features.flatten = ids) (fy : targets.flatten = ids) (j t : Nat) :
    (dense x features j).zip ((dense y targets t).zip (ids.map w)) =
      ids.map (fun i => (x i j, y i t, w i)) := by
  rw [dense_column _ _ fx, dense_column _ _ fy]
  simp only [List.map_map, List.zip_map', Function.comp_def]

-- Model one column of transpose_rows. Store the *local* position of
-- the row and its value, never its global ID. Stored zeros are entries.
abbrev Row (V : Type) := List (Nat × V)

def emit (j pos : Nat) (row : Row V) :=
  (row.filter (fun e => e.1 == j)).map (fun e => (pos,e.2))

def scatter (x : Nat → Row V) (ids : List Nat) (j : Nat) :=
  ids.zipIdx.foldl (fun out p => out ++ emit j p.2 (x p.1)) []

def transpose (rows : List (Row V)) (j : Nat) :=
  rows.zipIdx.flatMap (fun p => emit j p.2 p.1)

theorem sparse_column (x : Nat → Row V) (ids : List Nat) (j : Nat) :
    scatter x ids j = transpose (ids.map x) j := by
  have append (pairs : List (Nat × Nat)) (out : Row V) :
      pairs.foldl (fun a p => a ++ emit j p.2 (x p.1)) out =
        out ++ pairs.flatMap (fun p => emit j p.2 (x p.1)) := by
    induction pairs generalizing out with
    | nil => simp
    | cons p ps ih => rw [List.foldl_cons, ih, List.flatMap_cons, List.append_assoc]
  rw [scatter, append, List.nil_append, transpose, List.zipIdx_map, List.flatMap_map]
  rfl

theorem sparse_entry (x : Nat → Row V) (ids : List Nat) (j k : Nat) (v : V) :
    (k,v) ∈ scatter x ids j ↔ ∃ i, ids[k]? = some i ∧ (j,v) ∈ x i := by
  rw [sparse_column, transpose, List.zipIdx_map, List.flatMap_map]
  simp only [List.mem_flatMap, List.mem_zipIdx_iff_getElem?, emit, List.mem_map,
    List.mem_filter, beq_iff_eq, Prod.mk.injEq, Prod.map, id_eq]
  constructor
  · rintro ⟨⟨i,l⟩, hit, ⟨a,b⟩, ⟨inside, rfl⟩, rfl, rfl⟩
    exact ⟨i, hit, inside⟩
  · rintro ⟨i, hit, inside⟩
    exact ⟨(i,k), hit, (j,v), ⟨inside,rfl⟩, rfl, rfl⟩

-- The histogram pass reads only original column IDs. Its reserved
-- length is exact, including an empty column and repeated local reads.
def count (x : Nat → Row V) (ids : List Nat) (j : Nat) :=
  (ids.map fun i => (x i).countP (fun e => e.1 == j)).sum

theorem column_count (x : Nat → Row V) (ids : List Nat) (j : Nat) :
    (scatter x ids j).length = count x ids j := by
  rw [sparse_column, transpose, List.length_flatMap, count]
  let rows := ids.map x
  have first := List.zipIdx_map_fst 0 rows
  have same := congrArg (List.map (fun row : Row V => row.countP (fun e => e.1 == j))) first
  simpa only [rows, List.map_map, Function.comp_def, emit, List.length_map,
    List.countP_eq_length_filter] using congrArg List.sum same

theorem scatter_order (x : Nat → Row V) (ids : List Nat) (j : Nat)
    (ordered : ∀ i ∈ ids, (x i).Pairwise (fun a b => a.1 < b.1)) :
    ((scatter x ids j).map Prod.fst).Pairwise (· < ·) := by
  rw [sparse_column, transpose, List.zipIdx_map, List.flatMap_map]
  apply List.pairwise_map.mpr
  apply List.pairwise_flatMap.mpr
  constructor
  · intro p hp
    have mem : p.1 ∈ ids := List.mem_of_getElem? (List.mem_zipIdx_iff_getElem?.mp hp)
    apply List.pairwise_map.mpr
    apply List.pairwise_filter.mpr
    apply (ordered _ mem).imp
    simp only [Prod.map, id_eq, beq_iff_eq]
    intros
    omega
  · have order : ids.zipIdx.Pairwise (fun a b => a.2 < b.2) := by
      apply (List.pairwise_map (f := Prod.snd) (R := (· < ·))).mp
      rw [List.zipIdx_map_snd]
      exact List.pairwise_lt_range' 1
    apply order.imp
    intro a b lt u hu v hv
    obtain ⟨_, _, rfl⟩ := List.mem_map.mp hu
    obtain ⟨_, _, rfl⟩ := List.mem_map.mp hv
    exact lt

theorem local_positions (x : Nat → Row V) (ids : List Nat) (j : Nat)
    (ordered : ∀ i ∈ ids, (x i).Pairwise (fun a b => a.1 < b.1)) :
    ((scatter x ids j).map Prod.fst).Sublist (List.range ids.length) := by
  apply Sparse.ordered_sublist (scatter_order x ids j ordered)
  intro k h
  obtain ⟨⟨l,v⟩, mem, rfl⟩ := List.mem_map.mp h
  obtain ⟨i, hit, _⟩ := (sparse_entry _ _ _ _ _).mp mem
  exact (List.getElem?_eq_some_iff.mp hit).choose

-- A column is safe to center in place if every positive-weight row is
-- stored. The two cheap length checks in design::sparse are sufficient
-- because the local positions form an ordered sublist, with no duplicates.
def complete (n : Nat) (stored : List Nat) (active : Nat → Bool) :=
  let contributing := (List.range n).countP active
  stored.length = n ∨
    (contributing ≤ stored.length ∧ stored.countP active = contributing)

theorem complete_iff {n : Nat} {stored : List Nat} (within : stored.Sublist (List.range n))
    (active : Nat → Bool) :
    complete n stored active ↔ ∀ i < n, active i → i ∈ stored := by
  have sub := within.filter active
  unfold complete
  simp only [List.countP_eq_length_filter]
  constructor
  · rintro (size | ⟨_, size⟩) i hi on
    · rw [within.eq_of_length (by simpa)]
      exact List.mem_range.mpr hi
    · have mem := List.mem_filter.mpr ⟨List.mem_range.mpr hi, on⟩
      rw [← sub.eq_of_length size] at mem
      exact (List.mem_filter.mp mem).1
  · intro present
    have perm : (stored.filter active).Perm ((List.range n).filter active) := by
      have uniq : stored.Nodup := List.nodup_range.sublist within
      apply (List.perm_ext_iff_of_nodup (uniq.filter _) (List.nodup_range.filter _)).mpr
      intro i
      refine ⟨fun h => sub.subset h, fun h => ?_⟩
      obtain ⟨hi, on⟩ := List.mem_filter.mp h
      exact List.mem_filter.mpr ⟨present i (List.mem_range.mp hi) on, on⟩
    exact .inr ⟨perm.length_eq ▸ List.length_filter_le active stored, perm.length_eq⟩

theorem stored_anchor (x : Nat → Row V) (ids : List Nat) (j k : Nat) (active : Nat → Bool)
    (ordered : ∀ i ∈ ids, (x i).Pairwise (fun a b => a.1 < b.1))
    (full : complete ids.length ((scatter x ids j).map Prod.fst) active)
    (valid : k < ids.length) (on : active k) :
    ∃ v, (k,v) ∈ scatter x ids j ∧ (j,v) ∈ x ids[k] := by
  have mem := (complete_iff (local_positions x ids j ordered) active).mp full k valid on
  obtain ⟨⟨l,v⟩, pair, rfl⟩ := List.mem_map.mp mem
  obtain ⟨i, hit, cell⟩ := (sparse_entry _ _ _ _ _).mp pair
  rw [List.getElem?_eq_getElem valid] at hit
  exact ⟨v, pair, by rw [Option.some.inj hit]; exact cell⟩

theorem score_budget (limit ratios penalties folds : Nat) (hr : 0 < ratios) (hf : 0 < folds) :
    penalties ≤ limit / 8 / folds / ratios ↔ penalties * ratios * folds * 8 ≤ limit := by
  rw [Nat.le_div_iff_mul_le hr, Nat.le_div_iff_mul_le hf, Nat.le_div_iff_mul_le (by decide)]

-- A successful solve at fixed data and options. P includes the penalty
-- and its mixing ratio. S holds the coefficients and residuals; immutable
-- norms, scaled columns and centers are captured by step and loss.
structure Workspace (P S L : Type) where
  initial : S
  step : S → P → S
  loss : S → L

variable (solver : Workspace P S L)

-- Reference: start each ratio from a fresh workspace. Report only the
-- post-solve state for each penalty, including repeats at different slots.
def path (penalties : List P) :=
  ((penalties.scanl solver.step solver.initial).tail).map solver.loss

theorem warm_start (penalties : List P) (i : Nat) (inside : i < penalties.length) :
    (path solver penalties)[i]? =
      some (solver.loss ((penalties.take (i+1)).foldl solver.step solver.initial)) := by
  rw [path, List.getElem?_map, List.getElem?_tail, List.getElem?_scanl,
    ite_eq_left (show i+1 ≤ penalties.length from inside)]
  rfl

-- Native stream: overwrite the mutable state at the ratio boundary, keep
-- the entire error prefix, and push once after each update.
def push (acc : S × List L) (p : P) :=
  let next := solver.step acc.1 p
  (next, acc.2 ++ [solver.loss next])

def restart (acc : S × List L) (penalties : List P) :=
  penalties.foldl (push solver) (solver.initial, acc.2)

theorem ratio_reset (acc : S × List L) (penalties : List P) :
    restart solver acc penalties =
      (penalties.foldl solver.step solver.initial, acc.2 ++ path solver penalties) := by
  have replay (ps : List P) (s : S) (out : List L) :
      ps.foldl (push solver) (s,out) =
        (ps.foldl solver.step s, out ++ (ps.scanl solver.step s).tail.map solver.loss) := by
    induction ps generalizing s out with
    | nil => simp
    | cons p ps ih =>
      rw [List.foldl_cons, push, ih, List.foldl_cons, List.scanl_cons, List.tail_cons]
      cases ps <;> simp
  exact replay _ _ _

def stream (grids : List (List P)) :=
  (grids.foldl (restart solver) (solver.initial, [])).2

theorem fresh_ratios (grids : List (List P)) :
    stream solver grids = (grids.map (path solver)).flatten := by
  have all (gs : List (List P)) (acc : S × List L) :
      (gs.foldl (restart solver) acc).2 = acc.2 ++ (gs.map (path solver)).flatten := by
    induction gs generalizing acc with
    | nil => simp
    | cons g gs ih => simp only [List.foldl_cons, ih, ratio_reset, List.map_cons,
        List.flatten_cons, List.append_assoc]
  exact (all grids (solver.initial, [])).trans (List.nil_append _)

-- A single grid schedule fixes all row counts. Connect the computed
-- stream to the bounded merge without assuming a shape for worker scores.
theorem fold_column (grids : List (List P)) (folds : List (Workspace P S L))
    {width i : Nat} (positive : 0 < width) (hit : folds[i]? = some solver) :
    NativeColumns.trace width i (fun xs => [NativeColumns.unpack (grids.map List.length) xs])
      (folds.map fun w => stream w grids) = [some (grids.map (path solver))] := by
  have atFold : (folds.map fun w => stream w grids)[i]? = some (stream solver grids) := by
    simp [hit]
  have sizes : (grids.map (path solver)).map List.length = grids.map List.length := by
    simp [path, Function.comp_def]
  rw [NativeColumns.indexed_write positive _ atFold, fresh_ratios, ← sizes,
    NativeColumns.penalty_rows]

-- A row can hold dense or sparse features. Preparation (including
-- normalization and intercept handling) and validation are deterministic
-- functions of the ordered inputs; they need not agree across layouts.
abbrev Sample (X Y W : Type) := X × (Nat → Y) × W
abbrev Prepare (X Y W A P S L : Type) :=
  (Nat → A) → (Nat → List Y) → List W → List (Sample X Y W) → Workspace P S L

variable (prepare : Prepare X Y W A P S L) (columns : List X → Nat → A)

def gathered (train test : List (Sample X Y W)) :=
  prepare (columns (train.map Prod.fst)) (fun t => train.map fun p => p.2.1 t)
    (train.map fun p => p.2.2) test

def indexed (features : Nat → A) (tiles : List (List Nat)) (train test : List Nat)
    (x : Nat → X) (y : Nat → Nat → Y) (w : Nat → W) :=
  prepare features (dense y tiles) (train.map w)
    ((test.map x).zip ((test.map y).zip (test.map w)))

-- Instantiate packed with dense_column or sparse_column. The same original
-- weights go to each side as in a physical gather; no gap row sets a scale.
theorem indexed_fold (grids : List (List P)) (train test : List Nat)
    (x : Nat → X) (y : Nat → Nat → Y) (w : Nat → W)
    (features : Nat → A) (packed : ∀ j, features j = columns (train.map x) j)
    (tiles : List (List Nat)) (layout : tiles.flatten = train) :
    let rows := fun i => (x i, y i, w i)
    stream (indexed prepare features tiles train test x y w) grids =
      (grids.map (path (gathered prepare columns (train.map rows) (test.map rows)))).flatten := by
  intro rows
  have targets : dense y tiles = (fun t => train.map fun i => y i t) := by
    funext t
    rw [dense_column _ _ layout, List.map_map]
    rfl
  simp only [fresh_ratios, indexed, gathered, rows, funext packed, targets,
    List.map_map, Function.comp_def, List.zip_map']

theorem gap_rows (grids : List (List P)) (train test : List Nat)
    (before after : Nat → Sample X Y W)
    (same : ∀ i ∈ train ++ test, before i = after i)
    (features : Nat → A) (packed : ∀ j, features j = columns (train.map fun i => (before i).1) j)
    (tiles : List (List Nat)) (layout : tiles.flatten = train) :
    stream (indexed prepare features tiles train test (fun i => (before i).1)
      (fun i => (before i).2.1) (fun i => (before i).2.2)) grids =
      (grids.map (path (gathered prepare columns (train.map after) (test.map after)))).flatten := by
  rw [indexed_fold prepare columns grids train test _ _ _ features packed tiles layout]
  exact Baselines.fold_gap_invariance train test before after (gathered prepare columns)
    (fun score held => (grids.map (path (score held))).flatten) same

end IndexedTraining
