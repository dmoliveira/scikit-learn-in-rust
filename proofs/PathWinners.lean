import Selection

namespace PathWinners

-- A grid position names a candidate, even if parameter values repeat.
-- Scores are ranks of the computed finite criteria, larger is better.
abbrev Cell := Nat × Nat
abbrev Score := Cell → Int

def grid (rows cols : Nat) :=
  (List.range rows).flatMap fun i => (List.range cols).map (i, ·)

abbrev Earlier (x y : Cell) : Prop :=
  x.1 < y.1 ∨ (x.1 = y.1 ∧ x.2 < y.2)

theorem grid_positions (rows cols : Nat) (p : Cell) :
    p ∈ grid rows cols ↔ p.1 < rows ∧ p.2 < cols := by
  obtain ⟨i,j⟩ := p
  simp [grid]

theorem grid_order (rows cols : Nat) : (grid rows cols).Pairwise Earlier := by
  refine List.pairwise_flatMap.mpr ⟨?_, ?_⟩
  · intro i _
    exact List.pairwise_map.mpr (List.pairwise_lt_range.imp fun h => .inr ⟨rfl, h⟩)
  · apply List.pairwise_lt_range.imp
    intro i j lt x hx y hy
    obtain ⟨_, _, rfl⟩ := List.mem_map.mp hx
    obtain ⟨_, _, rfl⟩ := List.mem_map.mp hy
    exact .inl lt

-- Logistic solvers visit a whole penalty path for one ratio at a time.
-- The priority key, however, is (penalty index, ratio index).
def paths (penalties ratios : Nat) := (grid ratios penalties).map Prod.swap

theorem path_permutation (penalties ratios : Nat) :
    (paths penalties ratios).Perm (grid penalties ratios) := by
  have unique (n m : Nat) : (grid n m).Nodup := by
    apply (grid_order n m).imp
    rintro x _ lt rfl
    unfold Earlier at lt
    omega
  have distinct : (paths penalties ratios).Nodup := by
    unfold paths List.Nodup
    rw [List.pairwise_map]
    apply (unique ratios penalties).imp
    exact fun ne eq => ne (by simpa using congrArg Prod.swap eq)
  apply (List.perm_ext_iff_of_nodup distinct (unique _ _)).mpr
  rintro ⟨a,r⟩
  simp [paths, List.mem_map, grid_positions, Prod.swap]
  grind

-- A winner is present, has maximal score, and has no earlier equal.
abbrev Leads (score : Score) (x y : Cell) : Prop :=
  score y ≤ score x ∧ (score y = score x → ¬Earlier y x)

def Best (score : Score) (order : List Cell) (best : Cell) :=
  best ∈ order ∧ ∀ x ∈ order, Leads score best x

theorem unique_position {score : Score} {order : List Cell} {x y : Cell}
    (first : Best score order x) (second : Best score order y) : x = y := by
  obtain ⟨xy, earlier⟩ := first.2 _ second.1
  obtain ⟨yx, later⟩ := second.2 _ first.1
  unfold Earlier at earlier later
  apply Prod.ext <;> omega

-- Native per-fold update when refit is false. The first finite result
-- initializes the incumbent; all other cells use this same comparison.
def choose (score : Score) (x y : Cell) :=
  if score y > score x ∨ (score y = score x ∧ Earlier y x) then y else x

private theorem leads_both {score : Score} {best x y : Cell}
    (lead : Leads score best (choose score x y)) :
    Leads score best x ∧ Leads score best y := by
  unfold choose at lead
  split at lead <;> unfold Leads Earlier at * <;> omega

theorem priority_scan (score : Score) (first : Cell) (rest : List Cell) :
    Best score (first :: rest) (rest.foldl (choose score) first) := by
  induction rest generalizing first with
  | nil => simp [Best, Leads, Earlier]
  | cons x xs ih =>
    rw [List.foldl_cons]
    obtain ⟨mem, best⟩ := ih (choose score first x)
    obtain ⟨left, right⟩ := leads_both (best _ List.mem_cons_self)
    refine ⟨?_, ?_⟩
    · simp only [List.mem_cons] at mem ⊢
      rcases mem with h | h
      · rw [h]
        unfold choose
        split <;> simp
      · exact .inr (.inr h)
    · exact List.forall_mem_cons.mpr ⟨left, List.forall_mem_cons.mpr
        ⟨right, fun y h => best y (List.mem_cons_of_mem _ h)⟩⟩

-- The refit uses a strict comparison in priority order, starting at
-- (0,0). A second visit to that first position cannot break a tie.
def strict (score : Score) (n m : Nat) := Selection.winner score (0,0) (grid n m)

theorem strict_path (score : Score) {n m : Nat} (hn : 0 < n) (hm : 0 < m) :
    Best score (grid n m) (strict score n m) := by
  have initial : (0,0) ∈ grid n m := (grid_positions _ _ _).mpr ⟨hn,hm⟩
  have sorted : ((0,0) :: grid n m).Pairwise (fun x y => ¬Earlier y x) := by
    refine List.pairwise_cons.mpr ⟨fun x _ => ?_, (grid_order _ _).imp ?_⟩
    · simp [Earlier]
    · unfold Earlier
      intros
      omega
  obtain ⟨left, right, order, before, after⟩ := Selection.first_best score (0,0) (grid n m)
  have present : strict score n m ∈ (0,0) :: grid n m := by rw [order]; simp [strict]
  refine ⟨(List.mem_cons.mp present).elim (fun eq => eq.symm ▸ initial) id, ?_⟩
  intro p hp
  have here := List.mem_cons_of_mem (0,0) hp
  rw [order] at sorted here
  have later := (List.pairwise_cons.mp (List.pairwise_append.mp sorted).2.1).1
  unfold strict
  rcases List.mem_append.mp here with h | h
  · have lt := before p h
    exact ⟨by omega, by omega⟩
  rcases List.mem_cons.mp h with rfl | h
  · simp [Leads, Earlier]
  · exact ⟨after p h, fun _ => later p h⟩

-- Compare algorithms on the *same* table. Actual fold and aggregate
-- scores can differ. The result applies to any traversal of the cells.
theorem same_winner (score : Score) {n m : Nat} (hn : 0 < n) (hm : 0 < m)
    {first : Cell} {rest : List Cell} (order : (first :: rest).Perm (grid n m)) :
    rest.foldl (choose score) first = strict score n m := by
  obtain ⟨member, wins⟩ := priority_scan score first rest
  exact unique_position ⟨order.subset member, fun x h => wins x (order.symm.subset h)⟩
    (strict_path score hn hm)

-- Track the cloned winner vector, not just the winning score or the last
-- iterate. Its payload can contain the fitted coefficients and intercept.
variable {A : Type}

def save (score : Score) (payload : Cell → A) (best : Cell × A) (p : Cell) :=
  if score p > score best.1 ∨ (score p = score best.1 ∧ Earlier p best.1)
  then (p, payload p) else best

theorem fold_payload (score : Score) (payload : Cell → A) (first : Cell) (rest : List Cell) :
    rest.foldl (save score payload) (first, payload first) =
      let best := rest.foldl (choose score) first
      (best, payload best) := by
  induction rest generalizing first with
  | nil => rfl
  | cons p ps ih =>
    rw [List.foldl_cons, List.foldl_cons]
    have step : save score payload (first, payload first) p =
        (choose score first p, payload (choose score first p)) := by
      simp only [save, choose]
      split <;> rfl
    rw [step, ih]

theorem logistic_winner (score : Score) (payload : Cell → A) {n m : Nat}
    (hn : 0 < n) (hm : 0 < m) :
    ∃ first rest, paths n m = first :: rest ∧
      rest.foldl (save score payload) (first, payload first) =
        (strict score n m, payload (strict score n m)) := by
  have perm := path_permutation n m
  cases h : paths n m with
  | nil =>
    have := perm.symm.subset ((grid_positions n m (0,0)).mpr ⟨hn,hm⟩)
    simp [h] at this
  | cons first rest =>
    rw [h] at perm
    exact ⟨first, rest, rfl, by rw [fold_payload, same_winner score hn hm perm]⟩

-- Coordinate descent has the opposite axis priority. Store (ratio,
-- penalty) in evaluation order; the grid need not be numerically sorted.
theorem coordinate_winner (loss : Cell → Int) {ratios penalties : Nat}
    (hr : 0 < ratios) (ha : 0 < penalties) :
    let best := strict (fun p => -loss p) ratios penalties
    best.1 < ratios ∧ best.2 < penalties ∧
      ∀ p : Cell, p.1 < ratios → p.2 < penalties →
        loss best ≤ loss p ∧ (loss best = loss p → ¬Earlier p best) := by
  intro best
  obtain ⟨mem, wins⟩ := strict_path (fun p => -loss p) hr ha
  obtain ⟨r, a⟩ := (grid_positions _ _ _).mp mem
  refine ⟨r, a, ?_⟩
  intro p hp hq
  have lead := wins p ((grid_positions _ _ _).mpr ⟨hp,hq⟩)
  simpa [Leads, eq_comm] using lead

-- Ascending LARS grids scan all scored positions. Pursuit instead
-- compares only the budgets reached by every training fold.
theorem first_minimum (loss : Nat → Int) {n : Nat} (nonempty : 0 < n) :
    let best := Selection.bestIndex (fun i => -loss i) n
    best < n ∧ ∀ i < n, loss best ≤ loss i ∧ (loss best = loss i → best ≤ i) := by
  simpa [eq_comm] using Selection.best_index (fun i => -loss i) n nonempty

def common (first : Nat) (others : List Nat) := others.foldl min first

theorem common_steps (first : Nat) (others : List Nat) (budget : Nat) :
    budget ≤ common first others ↔ ∀ n ∈ first :: others, budget ≤ n := by
  induction others generalizing first with
  | nil => simp [common]
  | cons n ns ih =>
    change budget ≤ common (min first n) ns ↔ _
    rw [ih]
    simp only [List.forall_mem_cons, Nat.le_min, and_assoc]

def pursuit (loss : Nat → Int) (first : Nat) (others : List Nat) :=
  let n := common first others
  if n = 0 then 0 else Selection.bestIndex (fun i => -loss (i+1)) n + 1

theorem pursuit_budget (loss : Nat → Int) (first : Nat) (others : List Nat) :
    let best := pursuit loss first others
    (best = 0 ↔ 0 ∈ first :: others) ∧
    (∀ n ∈ first :: others, best ≤ n) ∧
    ∀ b > 0, (∀ n ∈ first :: others, b ≤ n) →
      loss best ≤ loss b ∧ (loss best = loss b → best ≤ b) := by
  intro best
  have hasStep : 0 < common first others ↔ 0 ∉ first :: others := by
    rw [show 0 < common first others ↔ 1 ≤ common first others from Iff.rfl, common_steps]
    constructor
    · intro all h
      have := all 0 h
      omega
    · intro absent n h
      exact Nat.pos_of_ne_zero (fun eq => absent (eq ▸ h))
  rw [← common_steps]
  by_cases positive : 0 < common first others
  · obtain ⟨bound, winner⟩ := first_minimum (fun i => loss (i+1)) positive
    simp only [best, pursuit, Nat.ne_of_gt positive, ↓reduceIte]
    refine ⟨by simp [hasStep.mp positive], bound, ?_⟩
    intro b hb all
    have := (common_steps _ _ b).mpr all
    obtain ⟨lower, tie⟩ := winner (b-1) (by omega)
    rw [Nat.sub_add_cancel hb] at lower tie
    exact ⟨lower, fun h => by have := tie h; omega⟩
  · have zero : common first others = 0 := by omega
    have empty : 0 ∈ first :: others := Classical.byContradiction (fun h => positive (hasStep.mpr h))
    have stop : best = 0 := by simp [best, pursuit, zero]
    refine ⟨by simp [stop, empty], by omega, ?_⟩
    intro b hb all
    have := all 0 empty
    omega

end PathWinners
