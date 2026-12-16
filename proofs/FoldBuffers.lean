import Stratified

namespace FoldBuffers

open Baselines CrossFit

-- Validation blocks in the actual visit order. The independent reference
-- takes the ceiling of rows left / folds left and advances a running cursor.
theorem remaining_size (n k f : Nat) (hf : f < k) :
    foldQuota n k f = (n - foldStart n k f + (k - f - 1)) / (k - f) := by
  have rem := Nat.mod_lt n (show 0 < k by omega)
  have pop := Nat.div_add_mod n k
  have left : n - foldStart n k f = (k - f) * (n / k) + (n % k - f) := by
    rw [foldStart, Nat.sub_mul]
    have := Nat.mul_le_mul_right (n / k) (Nat.le_of_lt hf)
    omega
  rw [left, Nat.mul_comm (k - f)]
  symm
  apply Nat.div_eq_of_lt_le
  all_goals
    rw [foldQuota]
    split <;> simp only [Nat.add_mul, Nat.one_mul, Nat.zero_mul] <;> omega

theorem block_limits (n k f : Nat) (hk : 2 ≤ k) (fits : k ≤ n) (hf : f < k) :
    let start := foldStart n k f
    let stop := foldStart n k (f + 1)
    start + foldQuota n k f = stop ∧ start < stop ∧ stop ≤ n ∧
      0 < n - foldQuota n k f := by
  intro start stop
  obtain ⟨_, last, step⟩ := fold_boundaries n k (by omega)
  have length : start + foldQuota n k f = stop := by
    rw [foldQuota, ← Nat.add_assoc]
    exact (step f).symm
  have final : stop ≤ n := by
    calc
      _ ≤ foldStart n k k := Nat.add_le_add (Nat.mul_le_mul_right _ hf) (by omega)
      _ = n := last
  have positive := Nat.div_pos fits (by omega)
  have twice := Nat.mul_le_mul_right (n / k) hk
  have pop := Nat.div_add_mod n k
  refine ⟨length, ?_, final, ?_⟩
  all_goals
    by_cases extra : f < n % k <;> simp only [foldQuota, extra, ↓reduceIte] at length ⊢ <;> omega

-- Only the boundary between long and short folds can trigger a rebuild.
theorem size_change (n k f : Nat) :
    foldQuota n k (f+1) ≠ foldQuota n k f ↔ f+1 = n % k := by
  unfold foldQuota
  split <;> split <;> omega

variable {X Y : Type}

-- X is one logical feature row; Y can represent an arbitrary target type.
-- The implementation keeps a test matrix and its row IDs, not test targets.
structure Buffer (X Y : Type) where
  train : List X
  targets : List Y
  test : List X
  indices : List Nat

def gather (x : Nat → X) (y : Nat → Y) (fold : Fold) : Buffer X Y :=
  ⟨fold.train.map x, fold.train.map y, fold.test.map x, fold.test⟩

def slice {α : Type} (xs : List α) (start stop : Nat) :=
  (xs.drop start).take (stop - start)

def patch {α : Type} (xs : List α) (start stop : Nat) (replace : List α) :=
  xs.take start ++ replace ++ xs.drop stop

def block (x : Nat → X) (y : Nat → Y) (n start stop : Nat) : Buffer X Y :=
  let features := (List.range n).map x
  let targets := (List.range n).map y
  ⟨features.take start ++ features.drop stop,
   targets.take start ++ targets.drop stop,
   slice features start stop, List.range' start (stop - start)⟩

private theorem suffix {α : Type} (x : Nat → α) (n start : Nat) :
    ((List.range n).map x).drop start = (List.range' start (n - start)).map x := by
  rw [← List.map_drop, List.range_eq_range', List.drop_range']
  simp

private theorem middle {α : Type} (x : Nat → α) (n start stop : Nat)
    (low : start ≤ stop) (high : stop ≤ n) :
    slice ((List.range n).map x) start stop = (List.range' start (stop - start)).map x := by
  have pieces : List.range' start (n - start) =
      List.range' start (stop - start) ++ List.range' stop (n - stop) := by
    have := List.range'_append_1 (s := start) (m := stop - start) (n := n - stop)
    rw [Nat.add_sub_of_le low, show stop - start + (n - stop) = n - start by omega] at this
    exact this.symm
  rw [slice, suffix, pieces, List.map_append, List.take_left' (by simp)]

theorem block_gather (x : Nat → X) (y : Nat → Y) (n k f : Nat)
    (hk : 2 ≤ k) (fits : k ≤ n) (hf : f < k) :
    block x y n (foldStart n k f) (foldStart n k (f+1)) =
      gather x y (contiguous n k f) := by
  obtain ⟨_, h, bound, _⟩ := block_limits n k f hk fits hf
  have start := Nat.le_trans (Nat.le_of_lt h) bound
  simp only [block, gather, contiguous, middle _ _ _ _ (Nat.le_of_lt h) bound, suffix,
    ← List.map_take, List.take_range, Nat.min_eq_left start, List.map_append]

-- `start` is read back from the previous indices, not recomputed from f.
-- The checks model slice and Zip shape requirements; only the training
-- target slice is refreshed from the original data.
def advance (old : Buffer X Y) (y : Nat → Y) (n next last : Nat) : Option (Buffer X Y) := do
  let start ← old.indices.head?
  if start ≤ next ∧ next ≤ old.train.length ∧ next ≤ old.targets.length ∧
      next ≤ n ∧ old.test.length = next - start then
    return ⟨patch old.train start next old.test,
      patch old.targets start next (slice ((List.range n).map y) start next),
      slice old.train start next, List.range' next (last - next)⟩
  else none

-- [front, A, B, back] with A held out. Prove that the slice read from
-- the old training array is exactly B, independently of the row payload.
private theorem exchange {α : Type} (x : Nat → α) (n a b c : Nat)
    (ab : a ≤ b) (bc : b ≤ c) (cn : c ≤ n) (same : b - a = c - b) :
    let old := (List.range a ++ List.range' b (n - b)).map x
    let test := (List.range' a (b - a)).map x
    patch old a b test = (List.range b ++ List.range' c (n - c)).map x ∧
      slice old a b = (List.range' b (c - b)).map x := by
  intro old test
  have front : List.range a ++ List.range' a (b - a) = List.range b := by
    rw [List.range'_eq_map_range, ← List.range_add, Nat.add_sub_of_le ab]
  have back : List.range' b (n - b) = List.range' b (c - b) ++ List.range' c (n - c) := by
    have h := List.range'_append_1 (s := b) (m := c - b) (n := n - c)
    rw [Nat.add_sub_of_le bc, show c - b + (n - c) = n - b by omega] at h
    exact h.symm
  have swap := fold_exchange ((List.range a).map x) test
    ((List.range' b (c - b)).map x) ((List.range' c (n - c)).map x) (by simp [test, same])
  have left : (List.range b).map x = (List.range a).map x ++ test := by
    rw [← front, List.map_append]
  unfold old patch slice
  simp only [test, List.length_map, List.length_range, List.length_range',
    Nat.add_sub_of_le ab] at swap
  rw [back, List.map_append, List.map_append, List.map_append, left]
  exact swap

theorem advance_gather (x : Nat → X) (y : Nat → Y) (n k f : Nat)
    (hk : 2 ≤ k) (fits : k ≤ n) (next : f+1 < k)
    (same : foldQuota n k (f+1) = foldQuota n k f) :
    advance (gather x y (contiguous n k f)) y n (foldStart n k (f+1))
      (foldStart n k (f+2)) = some (gather x y (contiguous n k (f+1))) := by
  obtain ⟨len, ab, bn, _⟩ := block_limits n k f hk fits (by omega)
  obtain ⟨len', bc, cn, _⟩ := block_limits n k (f+1) hk fits next
  let a := foldStart n k f
  let b := foldStart n k (f+1)
  let c := foldStart n k (f+2)
  change a + foldQuota n k f = b at len
  change b + foldQuota n k (f+1) = c at len'
  change a < b at ab
  change b < c at bc
  change b ≤ n at bn
  change c ≤ n at cn
  have size : b - a = c - b := by omega
  have safe : b ≤ a + (n - b) := by omega
  have alive : b - a ≠ 0 := Nat.ne_of_gt (Nat.sub_pos_of_lt ab)
  have px := exchange x n a b c (Nat.le_of_lt ab) (Nat.le_of_lt bc) cn size
  have py := exchange y n a b c (Nat.le_of_lt ab) (Nat.le_of_lt bc) cn size
  change advance (gather x y ⟨List.range a ++ List.range' b (n-b), List.range' a (b-a)⟩)
      y n b c = some (gather x y ⟨List.range b ++ List.range' c (n-c), List.range' b (c-b)⟩)
  simp [advance, gather, List.head?_range', alive, Nat.le_of_lt ab, safe, bn,
    middle y n a b (Nat.le_of_lt ab) bn, px.1, px.2, py.1, -List.map_append]

-- The size comparison uses the length of the previous *indices* array.
-- If the plan changes block size, discard the buffer and gather anew.
def load (x : Nat → X) (y : Nat → Y) (n k f : Nat) (old : Option (Buffer X Y)) :=
  let a := foldStart n k f
  let b := foldStart n k (f+1)
  match old with
  | none => some (block x y n a b)
  | some prev => if b - a = prev.indices.length then advance prev y n a b
    else some (block x y n a b)

def rolling (x : Nat → X) (y : Nat → Y) (n k : Nat) : Nat → Option (Buffer X Y)
  | 0 => load x y n k 0 none
  | f+1 => (rolling x y n k f).bind (fun prev => load x y n k (f+1) (some prev))

private theorem actual_size (n k f : Nat) (hk : 2 ≤ k) (fits : k ≤ n) (hf : f < k) :
    foldStart n k (f+1) - foldStart n k f = foldQuota n k f := by
  rw [← (block_limits n k f hk fits hf).1, Nat.add_sub_cancel_left]

private theorem load_next (x : Nat → X) (y : Nat → Y) (n k f : Nat)
    (hk : 2 ≤ k) (fits : k ≤ n) (next : f+1 < k) :
    load x y n k (f+1) (some (gather x y (contiguous n k f))) =
      some (gather x y (contiguous n k (f+1))) := by
  have old : (gather x y (contiguous n k f)).indices.length = foldQuota n k f := by
    simp only [gather, contiguous, List.length_range', actual_size n k f hk fits (by omega)]
  simp only [load, old, actual_size n k (f+1) hk fits next]
  split
  · exact advance_gather x y n k f hk fits next (by assumption)
  · rw [block_gather x y n k _ hk fits next]

theorem rolling_gather (x : Nat → X) (y : Nat → Y) (n k f : Nat)
    (hk : 2 ≤ k) (fits : k ≤ n) (hf : f < k) :
    rolling x y n k f = some (gather x y (contiguous n k f)) := by
  induction f with
  | zero => simp only [rolling, load, block_gather x y n k _ hk fits hf]
  | succ f ih =>
    rw [rolling, ih (by omega), Option.bind_some]
    exact load_next x y n k f hk fits hf

-- A selector fits on the first zip and scores on the second. Targets
-- for validation come from y.select(indices), never from the train buffer.
def pairs (buf : Buffer X Y) (y : Nat → Y) :=
  (buf.train.zip buf.targets, buf.test.zip (buf.indices.map y))

theorem paired_rows (x : Nat → X) (y : Nat → Y) (fold : Fold) :
    pairs (gather x y fold) y =
      (fold.train.map fun i => (x i, y i), fold.test.map fun i => (x i, y i)) := by
  simp only [pairs, gather, List.zip_map']

-- Training and validation are filled from a single pass over the input
-- in the stratified branch. The buffers are extended independently.
def push (x : Nat → X) (y : Nat → Y) (id : Nat → Nat) (f : Nat) (b : Buffer X Y) (i : Nat) :=
  if id i = f then
    { b with test := b.test ++ [x i], indices := b.indices ++ [i] }
  else
    { b with train := b.train ++ [x i], targets := b.targets ++ [y i] }

def scatterRows (x : Nat → X) (y : Nat → Y) (id : Nat → Nat) (n f : Nat) :=
  (List.range n).foldl (push x y id f) ⟨[], [], [], []⟩

theorem scatter_gather (x : Nat → X) (y : Nat → Y) (id : Nat → Nat) (n f : Nat) :
    scatterRows x y id n f = gather x y (stratified n id f) := by
  induction n with
  | zero => rfl
  | succ n ih =>
    simp only [scatterRows, List.range_succ, List.foldl_append, List.foldl_cons,
      List.foldl_nil] at ih ⊢
    rw [ih]
    by_cases h : id n = f <;>
      simp [push, h, gather, stratified, List.partition_eq_filter_filter, List.range_succ]

-- Count elements in the two flattened feature buffers, not only
-- target and index entries. The Rust constructor needs all four sizes.
theorem stratified_capacity {α : Type} (x : Nat → List α) (y : Nat → Y)
    (s : Stratified.Shuffle) (label : Nat → Nat) (n k f width : Nat)
    (hk : 2 ≤ k) (fits : k ≤ n) (hf : f < k)
    (shape : ∀ i < n, (x i).length = width) :
    let buf := scatterRows x y (Stratified.ids s n k label) n f
    let held := foldStart n k (f+1) - foldStart n k f
    buf.train.flatten.length = (n - held) * width ∧ buf.targets.length = n - held ∧
      buf.test.flatten.length = held * width ∧ buf.indices.length = held := by
  have cells (rows : List Nat) (valid : ∀ i ∈ rows, i < n) :
      (rows.map x).flatten.length = rows.length * width := by
    induction rows with
    | nil => simp
    | cons i is ih =>
      obtain ⟨head, tail⟩ := List.forall_mem_cons.mp valid
      rw [List.map_cons, List.flatten_cons, List.length_append, shape i head, ih tail,
        List.length_cons, Nat.succ_mul, Nat.add_comm]
  let plan := stratified n (Stratified.ids s n k label) f
  have tr : ∀ i ∈ plan.train, i < n := by
    simp [plan, stratified, List.partition_eq_filter_filter]
    exact fun _ h _ => h
  have te : ∀ i ∈ plan.test, i < n := by
    simp [plan, stratified, List.partition_eq_filter_filter]
    exact fun _ h _ => h
  obtain ⟨test, train, _⟩ := Stratified.fold_sizes s n k f label hk fits hf
  rw [scatter_gather, actual_size n k f hk fits hf]
  change (plan.train.map x).flatten.length = _ ∧ (plan.train.map y).length = _ ∧
    (plan.test.map x).flatten.length = _ ∧ plan.test.length = _
  rw [cells _ tr, cells _ te, List.length_map]
  unfold plan
  simp only [test, train, and_self]

-- Callbacks can carry state (including the complete observed trace) and
-- return the first error. `none` outside the Except is a bad buffer read.
variable {S E : Type}

def visit (next : Nat → Option (Buffer X Y) → Option (Buffer X Y))
    (call : S → Buffer X Y → Except E S) :
    List Nat → Option (Buffer X Y) → S → Option (Except E S)
  | [], _, state => some (.ok state)
  | f :: fs, old, state =>
    match next f old with
    | none => none
    | some buf =>
      match call state buf with
      | .error e => some (.error e)
      | .ok state' => visit next call fs (some buf) state'

private theorem fresh (next : Nat → Option (Buffer X Y) → Option (Buffer X Y))
    (ref : Nat → Buffer X Y) (call : S → Buffer X Y → Except E S) (k : Nat)
    (first : next 0 none = some (ref 0))
    (step : ∀ f, f+1 < k → next (f+1) (some (ref f)) = some (ref (f+1))) (state : S) :
    visit next call (List.range k) none state =
      some ((List.range k).foldlM (fun v f => call v (ref f)) state) := by
  have tail (m f : Nat) (old : Option (Buffer X Y)) (init : S) (bound : f + m ≤ k)
      (ready : next f old = some (ref f)) :
      visit next call (List.range' f m) old init =
        some ((List.range' f m).foldlM (fun v j => call v (ref j)) init) := by
    induction m generalizing f old init with
    | zero => rfl
    | succ m ih =>
      rw [List.range'_succ, visit, ready, List.foldlM_cons]
      dsimp only
      cases result : call init (ref f) with
      | error e => rfl
      | ok v =>
        cases m with
        | zero => rfl
        | succ m => exact ih _ _ v (by omega) (step f (by omega))
  rw [List.range_eq_range']
  exact tail k 0 none state (by omega) first

theorem visit_contiguous (x : Nat → X) (y : Nat → Y) (n k : Nat)
    (hk : 2 ≤ k) (fits : k ≤ n) (call : S → Buffer X Y → Except E S) (state : S) :
    visit (load x y n k) call (List.range k) none state =
      some ((List.range k).foldlM (fun v f => call v (gather x y (contiguous n k f))) state) := by
  apply fresh
  · exact rolling_gather x y n k 0 hk fits (by omega)
  · exact fun f hf => load_next x y n k f hk fits hf

theorem visit_stratified (x : Nat → X) (y : Nat → Y) (id : Nat → Nat) (n k : Nat)
    (call : S → Buffer X Y → Except E S) (state : S) :
    visit (fun f _ => some (scatterRows x y id n f)) call (List.range k) none state =
      some ((List.range k).foldlM (fun v f => call v (gather x y (stratified n id f))) state) := by
  apply fresh
  · rw [scatter_gather]
  · intro f _
    rw [scatter_gather]

-- Even if a row's target was present in a previous fold's training
-- storage, changing it cannot affect the buffer presented on its holdout.
-- The validation scorer can still fetch the changed target by its index.
theorem recycled_exclusion (x : Nat → X) (y z : Nat → Y) (n k i : Nat)
    (hk : 2 ≤ k) (fits : k ≤ n) (inside : i < n) (agree : ∀ j, j ≠ i → y j = z j) :
    ∃ f < k, ∃ buf, rolling x y n k f = some buf ∧ rolling x z n k f = some buf ∧
      buf.indices[i - foldStart n k f]? = some i ∧
      buf.test[i - foldStart n k f]? = some (x i) := by
  obtain ⟨f, hf, lo, hi, _⟩ := fold_block_cover n k i (by omega) inside
  have bound := (block_limits n k f hk fits hf).2.2.1
  obtain ⟨_, excluded, address⟩ := fold_scatter _ _ _ i lo hi bound
  have unchanged : (contiguous n k f).train.map z = (contiguous n k f).train.map y :=
    List.map_congr_left fun j hj => (agree j (fun e => excluded (e ▸ hj))).symm
  refine ⟨f, hf, _, rolling_gather x y n k f hk fits hf, ?_, address, ?_⟩
  · rw [rolling_gather x z n k f hk fits hf, gather, unchanged]
    rfl
  · simp only [gather, contiguous, List.getElem?_map, address, Option.map_some]

-- Sequential selection projects columns before splitting. RFECV projects
-- the stored rows inside each fold. A given row-wise projection commutes
-- with gathering (the chosen columns may differ between candidates).
def project {Z : Type} (p : X → Z) (b : Buffer X Y) : Buffer Z Y :=
  ⟨b.train.map p, b.targets, b.test.map p, b.indices⟩

theorem projected_fold {Z : Type} (p : X → Z) (x : Nat → X) (y : Nat → Y) (fold : Fold) :
    project p (gather x y fold) = gather (p ∘ x) y fold ∧
      pairs (project p (gather x y fold)) y =
        (fold.train.map fun i => (p (x i), y i), fold.test.map fun i => (p (x i), y i)) := by
  have same : project p (gather x y fold) = gather (p ∘ x) y fold := by
    simp only [project, gather, List.map_map]
  exact ⟨same, same.symm ▸ paired_rows (p ∘ x) y fold⟩

-- Count only source targets needed to construct each training vector.
-- No assumptions about the cost of cloning or how arrays are laid out.
def copyCost (n k : Nat) : Nat → Nat
  | 0 => n - foldQuota n k 0
  | f+1 => if foldQuota n k (f+1) = foldQuota n k f then foldQuota n k f
           else n - foldQuota n k (f+1)

def copies (n k m : Nat) := ((List.range m).map (copyCost n k)).sum
def fullCopies (n k m : Nat) := ((List.range m).map fun f => n - foldQuota n k f).sum

-- The fresh baseline copies each training complement. On any prefix,
-- including one that ends in a failed callback, rotation never copies more.
theorem copy_prefix (n k m : Nat) (hk : 2 ≤ k) (fits : k ≤ n) (bound : m ≤ k) :
    copies n k m ≤ fullCopies n k m ∧
      fullCopies n k m + foldStart n k m = m * n := by
  induction m with
  | zero => simp [copies, fullCopies, foldStart]
  | succ f ih =>
    obtain ⟨prev, sum⟩ := ih (by omega)
    obtain ⟨len, _, limit, _⟩ := block_limits n k f hk fits bound
    have cost : copyCost n k f ≤ n - foldQuota n k f := by
      cases f with
      | zero => exact Nat.le_refl _
      | succ g =>
        have before := (block_limits n k g hk fits (by omega)).1
        rw [copyCost]
        split <;> omega
    simp only [copies, fullCopies, List.range_succ, List.map_append, List.map_singleton,
      List.sum_append, List.sum_singleton, Nat.succ_mul] at prev sum ⊢
    omega

-- Charge a fold its held size, except that each fresh build replaces
-- this charge by n minus its held size. There is one initial build and
-- a second exactly when a nonzero remainder has been exhausted.
private theorem accounting (n k m : Nat) (hk : 2 ≤ k) (fits : k ≤ n)
    (bound : m+1 ≤ k) :
    copies n k (m+1) + 2 * foldQuota n k 0 +
        (if 0 < n % k ∧ n % k ≤ m then 2 * (n / k) else 0) =
      foldStart n k (m+1) + n + (if 0 < n % k ∧ n % k ≤ m then n else 0) := by
  induction m with
  | zero =>
    obtain ⟨len, _, limit, _⟩ := block_limits n k 0 hk fits bound
    rw [(fold_boundaries n k (by omega)).1, Nat.zero_add] at len
    simp only [copies, List.range_succ, List.range_zero, List.nil_append, List.map_singleton,
      List.sum_singleton, copyCost]
    split <;> omega
  | succ m ih =>
    have prev := ih (by omega)
    obtain ⟨len, _, limit, _⟩ := block_limits n k (m+1) hk fits bound
    have added : copies n k (m+1+1) = copies n k (m+1) + copyCost n k (m+1) := by
      rw [copies, List.range_succ, List.map_append, List.map_singleton, List.sum_append,
        List.sum_singleton]
      rfl
    rw [added, copyCost]
    by_cases same : foldQuota n k (m+1) = foldQuota n k m
    · have ne : m+1 ≠ n % k := fun e => (size_change n k m).2 e same
      rw [ite_eq_left same]
      simp only [show (0 < n % k ∧ n % k ≤ m+1) ↔ (0 < n % k ∧ n % k ≤ m) by omega]
      omega
    · have change := (size_change n k m).1 same
      have short : foldQuota n k (m+1) = n / k := by
        rw [foldQuota, ite_eq_right (by omega), Nat.add_zero]
      rw [ite_eq_right same]
      simp only [ite_eq_right (show ¬(0 < n % k ∧ n % k ≤ m) by omega)] at prev
      simp only [ite_eq_left (show 0 < n % k ∧ n % k ≤ m+1 by omega)]
      omega

theorem target_copies (n k : Nat) (hk : 2 ≤ k) (fits : k ≤ n) :
    copies n k k = (if n % k = 0 then 2 * (n - n / k) else 3 * n - 4 * (n / k) - 2) ∧
      fullCopies n k k = (k - 1) * n ∧
      copies n k k ≤ fullCopies n k k ∧ copies n k k < 3 * n := by
  have rem := Nat.mod_lt n (show 0 < k by omega)
  have last := (fold_boundaries n k (by omega)).2.1
  obtain ⟨le, full⟩ := copy_prefix n k k hk fits (Nat.le_refl _)
  have cost := accounting n k (k-1) hk fits (by omega)
  rw [Nat.sub_add_cancel (show 1 ≤ k by omega), last, foldQuota] at cost
  rw [Nat.sub_mul, Nat.one_mul]
  by_cases zero : n % k = 0
  · simp only [zero, Nat.lt_irrefl, false_and, ↓reduceIte] at cost ⊢
    omega
  · have pos : 0 < n % k := by omega
    simp only [zero, pos, show n % k ≤ k - 1 by omega, and_self, ↓reduceIte] at cost ⊢
    omega

end FoldBuffers
