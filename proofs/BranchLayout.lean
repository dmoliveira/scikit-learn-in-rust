import Sampling

namespace BranchLayout

-- One row of each successful branch, in declaration order. Values may
-- themselves be names or column identities; they need not be distinct.
variable {A B : Type}
abbrev Blocks (α : Type) := List (List α)
def widths (blocks : Blocks A) := blocks.map List.length
def start (ws : List Nat) (i : Nat) := (ws.take i).sum
def portion (ws : List Nat) (i : Nat) (row : List A) :=
  (row.drop (start ws i)).take (start ws (i+1) - start ws i)

theorem boundary (ws : List Nat) (i : Nat) (valid : i ≤ ws.length) :
    (Sampling.offsets 0 ws)[i]? = some (start ws i) := by
  rw [Sampling.offsets, List.getElem?_scanl, ite_eq_left valid, start, List.sum_eq_foldl]

-- Every checked_add must fit the index type. This is a width budget,
-- independent of a later allocation's row count or byte size.
def advance (limit base : Nat) : List Nat → Option Nat
  | [] => some base
  | w :: ws => if base + w ≤ limit then advance limit (base+w) ws else none

theorem width_budget (limit base : Nat) (ws : List Nat) (valid : base ≤ limit) :
    advance limit base ws =
      if base + ws.sum ≤ limit then some (base + ws.sum) else none := by
  induction ws generalizing base with
  | nil => simp [advance, valid]
  | cons w ws ih =>
    rw [advance, List.sum_cons, ← Nat.add_assoc]
    split
    · exact ih _ ‹_›
    · rw [ite_eq_right (by omega)]

private theorem step {ws : List Nat} {i w : Nat} (hit : ws[i]? = some w) :
    start ws (i+1) = start ws i + w := by
  simp [start, List.take_add_one, hit]

private theorem monotone (ws : List Nat) {i j : Nat} (le : i ≤ j) :
    start ws i ≤ start ws j := by
  unfold start
  induction le with
  | refl => exact Nat.le_refl _
  | step _ ih => rw [List.take_add_one, List.sum_append]; omega

-- The per-branch guard is necessary as well as sufficient. Equal final
-- widths alone can hide a change to an interior boundary.
theorem same_boundaries (fit query : List Nat) :
    fit = query ↔ fit.length = query.length ∧
      ∀ i ≤ fit.length, start fit i = start query i := by
  constructor
  · rintro rfl; simp
  · rintro ⟨count, agree⟩
    apply List.ext_getElem count
    intro i hi hj
    have a := step (List.getElem?_eq_getElem hi)
    have b := step (List.getElem?_eq_getElem hj)
    rw [agree (i+1) hi, agree i (Nat.le_of_lt hi)] at a
    omega

-- The same upper-bound search used for candidate grids skips all empty
-- intervals, including repeated endpoints at the start or in the middle.
theorem unique_owner (ws : List Nat) (col : Nat) (inside : col < ws.sum) :
    let i := Sampling.block 0 col ws
    i < ws.length ∧ start ws i ≤ col ∧ col < start ws (i+1) ∧
      ∀ j, start ws j ≤ col → col < start ws (j+1) → j = i := by
  intro i
  obtain ⟨lo, w, first, hit, last, low, high⟩ :=
    Sampling.grid_block 0 col ws (Nat.zero_le _) (by simpa)
  obtain ⟨valid, _⟩ := List.getElem?_eq_some_iff.mp hit
  rw [boundary ws i (Nat.le_of_lt valid)] at first
  rw [boundary ws (i+1) valid] at last
  have left : start ws i ≤ col := by rw [Option.some.inj first]; exact low
  have right : col < start ws (i+1) := by rw [Option.some.inj last]; exact high
  refine ⟨valid, left, right, ?_⟩
  intro j lower upper
  by_cases before : j < i
  · have := monotone ws (show j+1 ≤ i from before)
    omega
  by_cases after : i < j
  · have := monotone ws (show i+1 ≤ j from after)
    omega
  omega

theorem fitted_slice {ws : List Nat} {blocks : Blocks A} (matchesFit : widths blocks = ws)
    {i : Nat} {block : List A} (hit : blocks[i]? = some block) :
    portion ws i blocks.flatten = block := by
  have found : ws[i]? = some block.length := by
    rw [← matchesFit, widths, List.getElem?_map, hit]; rfl
  have offset : start ws i = (blocks.take i).flatten.length := by
    rw [start, ← matchesFit, widths, ← List.map_take, List.length_flatten]
  have split := List.take_append_drop i blocks
  obtain ⟨valid, eq⟩ := List.getElem?_eq_some_iff.mp hit
  rw [List.drop_eq_getElem_cons valid, eq] at split
  have flat := congrArg List.flatten split.symm
  rw [List.flatten_append, List.flatten_cons] at flat
  rw [portion, step found, Nat.add_sub_cancel_left, offset, flat, List.drop_left, List.take_left]

private theorem read_cell {ws : List Nat} {blocks : Blocks A} (matchesFit : widths blocks = ws)
    {i col : Nat} (valid : i < ws.length) (lo : start ws i ≤ col)
    (hi : col < start ws (i+1)) :
    ∃ block, blocks[i]? = some block ∧ col - start ws i < block.length ∧
      blocks.flatten[col]? = block[col - start ws i]? := by
  have size := congrArg List.length matchesFit
  rw [widths, List.length_map] at size
  have bound : i < blocks.length := by omega
  have hit := List.getElem?_eq_getElem bound
  have found : ws[i]? = some blocks[i].length := by
    rw [← matchesFit, widths, List.getElem?_map, hit]; rfl
  have width := step found
  refine ⟨_, hit, by omega, ?_⟩
  have packed := congrArg (fun row => row[col - start ws i]?) (fitted_slice matchesFit hit)
  simpa only [portion, List.getElem?_take, List.getElem?_drop, ite_eq_left (by omega :
    col - start ws i < start ws (i+1) - start ws i), Nat.add_sub_of_le lo] using packed

theorem name_and_value {ws : List Nat} {names : Blocks A} {values : Blocks B}
    (labels : widths names = ws) (data : widths values = ws) (col : Nat) (inside : col < ws.sum) :
    let i := Sampling.block 0 col ws
    let j := col - start ws i
    ∃ ns vs, names[i]? = some ns ∧ values[i]? = some vs ∧ j < ns.length ∧ j < vs.length ∧
      names.flatten[col]? = ns[j]? ∧ values.flatten[col]? = vs[j]? := by
  obtain ⟨valid, lo, hi, _⟩ := unique_owner ws col inside
  obtain ⟨ns, a, b, c⟩ := read_cell labels valid lo hi
  obtain ⟨vs, d, e, f⟩ := read_cell data valid lo hi
  exact ⟨ns, vs, a, d, b, e, c, f⟩

-- A native union checks the immediate left and right widths at *each*
-- node, not a flat list of all the leaf widths. Model a successful row
-- with no assumptions about how the two branch functions computed it.
inductive Tree (α : Type) where
  | leaf (row : List α)
  | join (left right : Tree α)

def row : Tree A → List A
  | .leaf xs => xs
  | .join l r => row l ++ row r

def leaves : Tree A → Blocks A
  | .leaf xs => [xs]
  | .join l r => leaves l ++ leaves r

def checked : Tree A → Tree B → Prop
  | .leaf _, .leaf _ => True
  | .join l r, .join a b =>
    (row a).length = (row l).length ∧ (row b).length = (row r).length ∧
      checked l a ∧ checked r b
  | _, _ => False

theorem union_order (t : Tree A) : row t = (leaves t).flatten := by
  induction t with
  | leaf => simp [row, leaves]
  | join l r a b => rw [row, leaves, List.flatten_append, a, b]

private theorem tree_widths {fit : Tree A} {query : Tree B} (ok : checked fit query)
    (same : (row query).length = (row fit).length) :
    widths (leaves query) = widths (leaves fit) := by
  induction fit generalizing query with
  | leaf xs =>
    cases query with
    | leaf ys => simpa [widths, leaves, row] using same
    | join => contradiction
  | join l r left right =>
    cases query with
    | leaf => contradiction
    | join a b =>
      obtain ⟨la, rb, ma, mb⟩ := ok
      have x := left ma la
      have y := right mb rb
      simp only [leaves, widths, List.map_append] at x y ⊢
      rw [x, y]

theorem nested_widths {l r : Tree A} {a b : Tree B}
    (ok : checked (.join l r) (.join a b)) :
    widths (leaves (.join a b)) = widths (leaves (.join l r)) := by
  apply tree_widths ok
  simp only [row, List.length_append, ok.1, ok.2.1]

theorem nested_slice {l r : Tree A} {a b : Tree B}
    (ok : checked (.join l r) (.join a b)) {i : Nat} {block : List B}
    (hit : (leaves (.join a b))[i]? = some block) :
    portion (widths (leaves (.join l r))) i (row (.join a b)) = block := by
  rw [union_order]
  exact fitted_slice (nested_widths ok) hit

-- The native sparse assembler visits local columns, emits only retained
-- entries and advances by the entire fitted width, not the stored count.
def sparse (keep : A → Bool) (base : Nat) : Blocks A → List (A × Nat)
  | [] => []
  | xs :: rest => (xs.zipIdx base).filter (fun p => keep p.1) ++
    sparse keep (base + xs.length) rest

theorem sparse_join (keep : A → Bool) (base : Nat) (blocks : Blocks A) :
    sparse keep base blocks = (blocks.flatten.zipIdx base).filter (fun p => keep p.1) := by
  induction blocks generalizing base with
  | nil => rfl
  | cons xs blocks ih =>
    rw [sparse, ih, List.flatten_cons, List.zipIdx_append, List.filter_append]

theorem sparse_order (keep : A → Bool) (blocks : Blocks A) :
    ((sparse keep 0 blocks).map Prod.snd).Sublist (List.range (widths blocks).sum) := by
  rw [sparse_join, ← show blocks.flatten.length = (widths blocks).sum from List.length_flatten,
    List.range_eq_range', ← List.zipIdx_map_snd]
  exact List.filter_sublist.map _

theorem sparse_cell (keep : A → Bool) (blocks : Blocks A) (v : A) (j : Nat) :
    (v, j) ∈ sparse keep 0 blocks ↔ blocks.flatten[j]? = some v ∧ keep v := by
  rw [sparse_join, List.mem_filter, List.mem_zipIdx_iff_getElem?]

theorem sparse_local (keep : A → Bool) {ws : List Nat} {blocks : Blocks A}
    (matchesFit : widths blocks = ws) {i k : Nat} {block : List A}
    (hit : blocks[i]? = some block) (inside : k < block.length) (v : A) :
    (v, start ws i + k) ∈ sparse keep 0 blocks ↔ block[k]? = some v ∧ keep v := by
  have found : ws[i]? = some block.length := by
    rw [← matchesFit, widths, List.getElem?_map, hit]; rfl
  have packed := congrArg (fun xs => xs[k]?) (fitted_slice matchesFit hit)
  simp only [portion, step found, Nat.add_sub_cancel_left, List.getElem?_take_of_lt inside,
    List.getElem?_drop] at packed
  rw [sparse_cell, packed]

-- A Python branch can be skipped (none) or active and genuinely empty
-- (some []). Both occupy zero columns. Only the latter records the cursor.
-- Nat keys stand for distinct validated branch names, not sort positions.
abbrev Slots (α : Type) := List (Nat × Option (List α))

def emit (slots : Slots A) := slots.flatMap (fun p => p.2.getD [])

def endpoints (base : Nat) : Option (List A) → Nat × Nat
  | none => (0, 0)
  | some xs => (base, base + xs.length)

def lookup (key base : Nat) : Slots A → Option (Nat × Nat)
  | [] => none
  | (name, block) :: rest =>
    if key = name then some (endpoints base block)
    else lookup key (base + (block.getD []).length) rest

private theorem skip_slots (before after : Slots A) (key base : Nat)
    (absent : key ∉ before.map Prod.fst) :
    lookup key base (before ++ after) = lookup key (base + (emit before).length) after := by
  induction before generalizing base with
  | nil => simp [emit]
  | cons p rest ih =>
    obtain ⟨name, block⟩ := p
    simp only [List.map_cons, List.mem_cons, not_or] at absent
    rw [List.cons_append, lookup, ite_eq_right absent.1, ih _ absent.2]
    simp [emit, Nat.add_assoc]

theorem named_range (before after : Slots A) (key : Nat) (block : Option (List A))
    (distinct : ((before ++ (key, block) :: after).map Prod.fst).Nodup) :
    lookup key 0 (before ++ (key, block) :: after) =
      some (endpoints (emit before).length block) := by
  rw [List.map_append, List.map_cons] at distinct
  have absent : key ∉ before.map Prod.fst :=
    fun h => (List.nodup_append.mp distinct).2.2 _ h _ List.mem_cons_self rfl
  rw [skip_slots _ _ _ _ absent, Nat.zero_add, lookup, ite_eq_left rfl]

theorem named_slice (before after : Slots A) (key : Nat) (block : Option (List A))
    (distinct : ((before ++ (key, block) :: after).map Prod.fst).Nodup) :
    let slots := before ++ (key, block) :: after
    (lookup key 0 slots).map (fun span =>
      ((emit slots).drop span.1).take (span.2 - span.1)) = some (block.getD []) := by
  dsimp only
  rw [named_range before after key block distinct, Option.map_some]
  cases block with
  | none => simp [endpoints]
  | some xs =>
    have packed : emit (before ++ (key, some xs) :: after) = emit before ++ (xs ++ emit after) :=
      by simp [emit]
    simp only [endpoints, packed, List.drop_left, Nat.add_sub_cancel_left, List.take_left]
    rfl

-- Even a dropped selector consumes its input positions. Repetitions
-- and overlaps do not duplicate or reorder the unselected remainder.
def remaining (n : Nat) (selectors : Blocks Nat) :=
  (List.range n).filter fun j => !selectors.flatten.contains j

theorem remainder_columns (n : Nat) (selectors : Blocks Nat) :
    (remaining n selectors).Pairwise (· < ·) ∧
      ∀ j, j ∈ remaining n selectors ↔ j < n ∧ ∀ ids ∈ selectors, j ∉ ids := by
  refine ⟨List.pairwise_lt_range.filter _, ?_⟩
  simp [remaining, List.mem_flatten]

-- Resolve an integer position once, after distinguishing integer selectors
-- from masks. Reject out-of-range negatives rather than wrapping repeatedly.
def position (n : Nat) (i : Int) : Option Nat :=
  let j := if i < 0 then i + n else i
  if 0 ≤ j ∧ j < n then some j.toNat else none

theorem position_alias (n : Nat) (i : Int) (j : Nat) :
    position n i = some j ↔ j < n ∧ (i = j ∨ i = (j : Int) - n) := by
  by_cases h : i < 0 <;> simp [position, h] <;> omega

theorem signed_positions (n : Nat) (xs : List Int) :
    (xs.mapM (position n)).isSome ↔ ∀ i ∈ xs, -(n : Int) ≤ i ∧ i < n := by
  induction xs with
  | nil => simp
  | cons x xs ih =>
    have one : (position n x).isSome ↔ -(n : Int) ≤ x ∧ x < n := by
      by_cases h : x < 0 <;> simp [position, h] <;> omega
    rw [List.mapM_cons, List.forall_mem_cons, ← one, ← ih]
    cases position n x <;> cases xs.mapM (position n) <;> simp

-- An explicit selector is an ordered gather, including repeated IDs.
-- A selected coordinate points to the same input for names and values.
def select (ids : List Nat) (x : List A) := ids.map (fun j => x[j]?)

theorem selected_column (ids : List Nat) (names : List A) (values : List B)
    (k j : Nat) (hit : ids[k]? = some j) :
    (select ids names)[k]? = some names[j]? ∧ (select ids values)[k]? = some values[j]? := by
  simp [select, hit]

end BranchLayout
