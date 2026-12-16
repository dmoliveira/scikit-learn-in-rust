import Baselines
import ClassColumns
import Selection

namespace Voting

open ClassColumns

-- One query, one slot per declared estimator. `none` denotes "drop".
-- Predictors are already in declaration order, even after parallel fits.
variable {α β : Type}

def predictions (slots : List (Option α × β)) := slots.filterMap Prod.fst
def weights (slots : List (Option α × β)) :=
  (slots.filter fun p => p.1.isSome).map Prod.snd
def active (slots : List (Option α × β)) :=
  slots.filterMap fun p => p.1.map fun x => (x, p.2)

-- Packing the two axes independently does not shift a weight past its
-- member. In particular, a zero weight is not the same as a dropped slot.
theorem weight_pairs (slots : List (Option α × β)) :
    (predictions slots).length = (weights slots).length ∧
      (predictions slots).zip (weights slots) = active slots := by
  induction slots with
  | nil => exact ⟨rfl, rfl⟩
  | cons p tail ih =>
    obtain ⟨x, w⟩ := p
    cases x <;> simp [predictions, weights, active] at ih ⊢ <;> exact ih

theorem active_position (before after : List (Option α × β)) (x : α) (w : β) :
    let slots := before ++ (some x, w) :: after
    let j := (predictions before).length
    (predictions slots)[j]? = some x ∧ (weights slots)[j]? = some w ∧
      predictions (before ++ (none, w) :: after) = predictions (before ++ after) ∧
      weights (before ++ (none, w) :: after) = weights (before ++ after) := by
  have same := (weight_pairs before).1
  simp only [predictions, weights] at same
  simp [predictions, weights, same]

-- Soft voting takes one weighted mean per code. Regression takes a single
-- mean. Use exact rationals, with the undefined result represented by none.
def numerator (pairs : List (Rat × Rat)) := (pairs.map fun p => p.1 * p.2).sum
def total {γ : Type} (pairs : List (γ × Rat)) := (pairs.map Prod.snd).sum
def average (pairs : List (Rat × Rat)) :=
  if total pairs = 0 then none else some (numerator pairs / total pairs)

theorem signed_average (pairs : List (Rat × Rat)) (y : Rat) :
    (average pairs = none ↔ total pairs = 0) ∧
      (average pairs = some y ↔ total pairs ≠ 0 ∧ y * total pairs = numerator pairs) := by
  by_cases cancelled : total pairs = 0
  · simp [average, cancelled]
  simp [average, cancelled]
  exact ⟨fun eq => by rw [← eq, Rat.div_mul_cancel cancelled],
    fun h => by rw [← h, Rat.mul_div_cancel cancelled]⟩

-- Recover the dot product directly from the original slots. A dropped
-- regressor contributes neither to the numerator nor to the denominator.
theorem active_average (slots : List (Option Rat × Rat)) :
    let ws := weights slots
    average ((predictions slots).zip ws) =
      if ws.sum = 0 then none
      else some ((slots.map fun p => p.1.getD 0 * p.2).sum / ws.sum) := by
  have dot : numerator (active slots) = (slots.map fun p => p.1.getD 0 * p.2).sum := by
    induction slots with
    | nil => rfl
    | cons p tail ih =>
      obtain ⟨x, w⟩ := p
      cases x <;> simp [active, numerator, Rat.zero_add] at ih ⊢ <;> rw [ih]
  have denom : total ((predictions slots).zip (weights slots)) = (weights slots).sum := by
    rw [total, List.map_snd_zip (Nat.le_of_eq (weight_pairs slots).1.symm)]
  rw [(weight_pairs slots).2] at denom
  simp only [average, denom, (weight_pairs slots).2, dot]

-- Even a negative common factor divides out. This also preserves cancellation.
theorem rescale_weights (pairs : List (Rat × Rat)) (scale : Rat) (nonzero : scale ≠ 0) :
    average (pairs.map fun p => (p.1, p.2 * scale)) = average pairs := by
  have factors :
      total (pairs.map fun p => (p.1, p.2 * scale)) = total pairs * scale ∧
      numerator (pairs.map fun p => (p.1, p.2 * scale)) = numerator pairs * scale := by
    induction pairs with
    | nil => simp [total, numerator]
    | cons p tail ih =>
      simp only [total, numerator, List.map_cons, List.sum_cons] at ih ⊢
      rw [ih.1, ih.2, Rat.add_mul, Rat.add_mul, Rat.mul_assoc]
      exact ⟨rfl, rfl⟩
  cases result : average pairs with
  | none =>
    rw [(signed_average _ 0).1, factors.1, (signed_average _ 0).1.mp result, Rat.zero_mul]
  | some y =>
    obtain ⟨nz, eq⟩ := (signed_average _ y).2.mp result
    rw [(signed_average _ y).2, factors.1, factors.2, ← Rat.mul_assoc, eq]
    simp [Rat.mul_eq_zero, nz, nonzero]

theorem voting_bounds (pairs : List (Rat × Rat)) (lo hi : Rat)
    (positive : 0 < total pairs)
    (bounds : ∀ p ∈ pairs, 0 ≤ p.2 ∧ lo ≤ p.1 ∧ p.1 ≤ hi) :
    ∃ y, average pairs = some y ∧ lo ≤ y ∧ y ≤ hi := by
  have weighted : lo * total pairs ≤ numerator pairs ∧ numerator pairs ≤ hi * total pairs := by
    clear positive
    induction pairs with
    | nil => simp [numerator, total]
    | cons p tail ih =>
      obtain ⟨hw, hl, hh⟩ := bounds p List.mem_cons_self
      have left := Rat.mul_le_mul_of_nonneg_right hl hw
      have right := Rat.mul_le_mul_of_nonneg_right hh hw
      specialize ih (fun q h => bounds q (List.mem_cons_of_mem p h))
      simp only [numerator, total, List.map_cons, List.sum_cons] at ih ⊢
      rw [Rat.mul_add, Rat.mul_add]
      grind
  have nz := Rat.ne_of_gt positive
  have inv := Rat.le_of_lt (Rat.inv_pos.mpr positive)
  refine ⟨numerator pairs / total pairs, by simp [average, nz], ?_, ?_⟩
  · have h := Rat.mul_le_mul_of_nonneg_right weighted.1 inv
    rwa [← Rat.div_def, ← Rat.div_def, Rat.mul_div_cancel nz] at h
  · have h := Rat.mul_le_mul_of_nonneg_right weighted.2 inv
    rwa [← Rat.div_def, ← Rat.div_def, Rat.mul_div_cancel nz] at h

-- Recover the entire member vector at a given class from the flattened
-- transform. This compares inputs to averaging before any rounding.
def flatColumn (rows : List (Nat → Rat)) (width c : Nat) :=
  rows.mapIdx fun j _ => ((flat width rows)[j * width + c]?).getD 0

theorem flat_average (slots : List (Option (Nat → Rat) × Rat)) (width c : Nat)
    (inside : c < width) :
    let rows := predictions slots
    let ws := weights slots
    flatColumn rows width c = rows.map (fun row => row c) ∧
      average ((flatColumn rows width c).zip ws) =
        average ((active slots).map fun p => (p.1 c, p.2)) := by
  intro rows ws
  have values : flatColumn rows width c = rows.map (fun row => row c) := by
    apply List.mapIdx_eq_iff.mpr
    intro j
    rw [List.getElem?_map]
    cases h : rows[j]? with
    | none => rfl
    | some row => rw [(flat_member width rows j c row h inside).2]; rfl
  refine ⟨values, ?_⟩
  rw [values, List.zip_map_left, show rows.zip ws = active slots from (weight_pairs slots).2]
  rfl

-- Direct specification: each active member supplies the probability it
-- associates with code c. Members can have different local class orders.
theorem soft_lookup (width c : Nat) (inside : c < width)
    (members : List (List Nat × List Rat)) (ws : List Rat) (count : members.length = ws.length)
    (valid : ∀ p ∈ members, p.1.Perm (List.range width) ∧ p.1.length = p.2.length) :
    let rows := members.map fun p => aligned (List.range width) p.1 p.2 0
    (rows.zip ws).length = members.length ∧ average ((rows.map (fun row => row c)).zip ws) =
      average ((members.map (fun p => ((p.1.zip p.2).lookup c).getD 0)).zip ws) := by
  refine ⟨by simp [count], ?_⟩
  simp only [List.map_map, Function.comp_def]
  congr 2
  apply List.map_congr_left
  intro p hp
  obtain ⟨perm, shape⟩ := valid p hp
  exact aligned_column List.pairwise_lt_range
    ((complete_columns List.pairwise_lt_range).mpr perm).1 p.2 shape 0 (List.getElem?_range inside)

abbrev Block := (Nat → Rat) × Rat

def component (rows : List Block) (c : Nat) :=
  rows.map fun p => (p.1 c, p.2)

private theorem sum_step (codes : List Nat) (a b : Nat → Rat) (w : Rat) :
    (codes.map fun c => a c * w + b c).sum = (codes.map a).sum * w + (codes.map b).sum := by
  induction codes with
  | nil => simp [Rat.add_zero]
  | cons c cs ih =>
    simp only [List.map_cons, List.sum_cons, ih, Rat.add_mul]
    grind

-- A signed mixture need not be bounded by [0,1], but if every member
-- distributes one unit of mass the quotient still sums to one.
theorem soft_mass (rows : List Block) (width : Nat) (nonzero : total rows ≠ 0)
    (normalized : ∀ p ∈ rows, ((List.range width).map p.1).sum = 1) :
    ((List.range width).map fun c => (average (component rows c)).getD 0).sum = 1 := by
  have mass : ((List.range width).map fun c => numerator (component rows c)).sum = total rows := by
    clear nonzero
    induction rows with
    | nil =>
      simp [numerator, component, total]
      induction width <;> simp_all [List.range_succ, Rat.add_zero]
    | cons p tail ih =>
      specialize ih (fun q h => normalized q (List.mem_cons_of_mem p h))
      have step (c : Nat) :
          numerator (component (p :: tail) c) = p.1 c * p.2 + numerator (component tail c) := by
        simp [numerator, component]
      simp only [step]
      rw [sum_step _ p.1 _ p.2, normalized p List.mem_cons_self, ih, Rat.one_mul]
      simp [total]
  have denom (c : Nat) : total (component rows c) = total rows := by
    simp [total, component, Function.comp_def]
  simp only [average, denom, ite_eq_right nonzero, Option.getD_some, Rat.div_def]
  have factor (codes : List Nat) :
      (codes.map fun c => numerator (component rows c) * (total rows)⁻¹).sum =
        (codes.map fun c => numerator (component rows c)).sum * (total rows)⁻¹ := by
    induction codes with
    | nil => simp
    | cons c cs ih => simp only [List.map_cons, List.sum_cons, ih, Rat.add_mul]
  rw [factor, mass, Rat.mul_inv_cancel _ nonzero]

-- Decode the winning class index. Integer scores stand for the ordering
-- of the computed values *after* normalization, including any exact ties.
theorem winning_label (keys : List Nat) (sorted : keys.Pairwise (· < ·))
    (nonempty : keys ≠ []) (score : Nat → Int) :
    let i := Selection.bestIndex score keys.length
    ∃ label, keys[i]? = some label ∧ slot keys label = i ∧
      ∀ other ∈ keys, score (slot keys other) ≤ score i ∧
        (score (slot keys other) = score i → label ≤ other) := by
  intro i
  obtain ⟨bound, wins⟩ := Selection.best_index score keys.length (List.length_pos_iff.mpr nonempty)
  have hit := List.getElem?_eq_getElem bound
  refine ⟨keys[i], hit, ordered_slot sorted hit, ?_⟩
  intro other known
  obtain ⟨j, hj, rfl⟩ := List.mem_iff_getElem.mp known
  rw [ordered_slot sorted (List.getElem?_eq_getElem hj)]
  refine ⟨(wins j hj).1, ?_⟩
  intro tied
  have earlier : i ≤ j := (wins j hj).2 tied
  rcases Nat.eq_or_lt_of_le earlier with eq | lt
  · subst j
    exact Nat.le_refl _
  · exact Nat.le_of_lt (List.pairwise_iff_getElem.mp sorted i j bound hj lt)

-- hard_vote_indices: codes may repeat or arrive out of order. The
-- eligible interval ends at the largest code for this particular row.
def lastCode (codes : List Nat) := codes.foldl max 0

theorem last_code (codes : List Nat) (nonempty : codes ≠ []) :
    lastCode codes ∈ codes ∧ ∀ j ∈ codes, j ≤ lastCode codes := by
  rw [lastCode, List.foldl_max]
  cases h : codes.max? with
  | none => exact (nonempty (List.max?_eq_none_iff.mp h)).elim
  | some last => simpa using List.max?_eq_some_iff.mp h

def Leads (score : Nat → Int) (best i : Nat) :=
  score i ≤ score best ∧ (score i = score best → best ≤ i)

def scan (score : Nat → Int) (codes : List Nat) (start : Nat) :=
  codes.foldl (fun best i =>
    if score best < score i ∨ (score best = score i ∧ i < best) then i else best) start

theorem visited_bins (score : Nat → Int) (codes : List Nat) (start : Nat) :
    let best := scan score codes start
    best ∈ start :: codes ∧ ∀ i ∈ start :: codes, Leads score best i := by
  induction codes generalizing start with
  | nil => simp [scan, Leads]
  | cons i tail ih =>
    let next := if score start < score i ∨ (score start = score i ∧ i < start) then i else start
    have pick : (next = start ∨ next = i) ∧ Leads score next start ∧ Leads score next i := by
      unfold next Leads
      split <;> omega
    obtain ⟨belongs, wins⟩ := ih next
    change scan score tail next ∈ start :: i :: tail ∧
      ∀ j ∈ start :: i :: tail, Leads score (scan score tail next) j
    constructor
    · simp only [List.mem_cons] at belongs ⊢
      grind
    · have leader := wins next List.mem_cons_self
      intro j hj
      rcases List.mem_cons.mp hj with rfl | hj
      · unfold Leads at *
        omega
      rcases List.mem_cons.mp hj with rfl | hj
      · unfold Leads at *
        omega
      exact wins j (List.mem_cons_of_mem _ hj)

def firstZero (score : Nat → Int) (last : Nat) :=
  (List.range (last+1)).find? fun j => score j == 0

theorem first_zero (score : Nat → Int) (last z : Nat) :
    (firstZero score last = some z ↔ z ≤ last ∧ score z = 0 ∧ ∀ i < z, score i ≠ 0) ∧
      (firstZero score last = none ↔ ∀ i ≤ last, score i ≠ 0) := by
  constructor
  · rw [firstZero, List.find?_eq_some_iff_getElem]
    simp only [beq_iff_eq, List.getElem_range, List.length_range]
    grind
  · simp [firstZero, List.find?_eq_none, Nat.lt_succ_iff]

def choose (score : Nat → Int) (codes : List Nat) :=
  let best := scan score codes 0
  if score best ≤ 0 then (firstZero score (lastCode codes)).getD best else best

-- Use only comparisons of the completed totals, including comparisons
-- with zero. No exactness assumption on how visited totals were obtained.
theorem hard_choice (score : Nat → Int) (codes : List Nat) (nonempty : codes ≠ [])
    (gaps : ∀ j, j ∉ codes → score j = 0) :
    choose score codes ≤ lastCode codes ∧
      ∀ j ≤ lastCode codes, Leads score (choose score codes) j := by
  obtain ⟨member, wins⟩ := visited_bins score codes 0
  let best := scan score codes 0
  have inside : best ≤ lastCode codes := by
    rcases List.mem_cons.mp member with eq | seen
    · rw [show best = 0 from eq]
      exact Nat.zero_le _
    · exact (last_code codes nonempty).2 _ seen
  have visits (j : Nat) (hj : j ∈ codes) := wins j (List.mem_cons_of_mem _ hj)
  change (∀ j ∈ codes, Leads score best j) at visits
  by_cases positive : 0 < score best
  · have chosen : choose score codes = best :=
      ite_eq_right (show ¬score best ≤ 0 by omega)
    rw [chosen]
    refine ⟨inside, ?_⟩
    intro j _
    by_cases seen : j ∈ codes
    · exact visits j seen
    · unfold Leads
      rw [gaps j seen]
      omega
  · have chosen : choose score codes = (firstZero score (lastCode codes)).getD best :=
      ite_eq_left (show score best ≤ 0 by omega)
    rw [chosen]
    cases h : firstZero score (lastCode codes) with
    | none =>
      refine ⟨inside, ?_⟩
      intro j hj
      by_cases seen : j ∈ codes
      · exact visits j seen
      · exact ((first_zero score _ j).2.mp h j hj (gaps j seen)).elim
    | some z =>
      obtain ⟨bound, zero, first⟩ := (first_zero score _ z).1.mp h
      refine ⟨bound, ?_⟩
      intro j _
      have le : score j ≤ 0 := by
        by_cases seen : j ∈ codes
        · have := (visits j seen).1
          omega
        · exact Int.le_of_eq (gaps j seen)
      change Leads score z j
      unfold Leads
      rw [zero]
      exact ⟨le, fun eq => Nat.le_of_not_lt (fun lt => first j lt eq)⟩

-- A full ascending scan gives the same code as the two shorter scans.
private theorem dense_spec (score : Nat → Int) (width j : Nat) (inside : j < width)
    (wins : ∀ i < width, Leads score j i) : j = Selection.bestIndex score width := by
  obtain ⟨bound, best⟩ := Selection.best_index score width (by omega)
  have := wins _ bound
  specialize best _ inside
  unfold Leads at this
  omega

theorem hard_search (score : Nat → Int) (codes : List Nat) (nonempty : codes ≠ [])
    (gaps : ∀ j, j ∉ codes → score j = 0) :
    choose score codes = Selection.bestIndex score (lastCode codes + 1) := by
  obtain ⟨inside, wins⟩ := hard_choice score codes nonempty gaps
  exact dense_spec _ _ _ (by omega) (fun i hi => wins i (by omega))

-- The native dense path scans all trained classes. With nonnegative
-- totals, the extra unvisited suffix cannot displace the row-local winner.
theorem dense_vote (score : Nat → Int) (codes : List Nat) (width : Nat)
    (nonempty : codes ≠ []) (valid : ∀ j ∈ codes, j < width)
    (gaps : ∀ j, j ∉ codes → score j = 0) (nonneg : ∀ j ∈ codes, 0 ≤ score j) :
    choose score codes = Selection.bestIndex score width := by
  obtain ⟨inside, wins⟩ := hard_choice score codes nonempty gaps
  obtain ⟨hit, upto⟩ := last_code codes nonempty
  have limit := valid _ hit
  have bound := nonneg _ hit
  have high := (wins _ (Nat.le_refl _)).1
  apply dense_spec _ _ _ (by omega)
  intro i _
  by_cases inRange : i ≤ lastCode codes
  · exact wins i inRange
  · have absent : i ∉ codes := fun h => inRange (upto _ h)
    unfold Leads
    rw [gaps _ absent]
    omega

-- The scratch table is a function on bin indices. The update is
-- arbitrary here, so repeated writes (including rounded additions) are
-- in voter order. Clear only the touched bins before the next query.
def tally (add : α → β → α) (votes : List (Nat × β)) (init : Nat → α) :=
  votes.foldl (fun s vote j => if j = vote.1 then add (s j) vote.2 else s j) init

theorem tally_bin (add : α → β → α) (votes : List (Nat × β)) (init : Nat → α) (j : Nat) :
    tally add votes init j =
      ((votes.filter (fun v => v.1 == j)).map Prod.snd).foldl add (init j) := by
  induction votes generalizing init with
  | nil => rfl
  | cons p tail ih =>
    rw [tally, List.foldl_cons, ← tally, ih]
    by_cases hit : p.1 = j
    · simp [hit]
    · simp [hit, Ne.symm hit]

theorem untouched_bin (add : α → β → α) (votes : List (Nat × β)) (init : Nat → α)
    (j : Nat) (absent : j ∉ votes.map Prod.fst) : tally add votes init j = init j := by
  have empty : votes.filter (fun v => v.1 == j) = [] := by
    apply List.filter_eq_nil_iff.mpr
    intro p hp
    simp only [beq_iff_eq]
    exact fun eq => absent (List.mem_map.mpr ⟨p, hp, eq⟩)
  rw [tally_bin, empty]
  rfl

def clearBins (zero : α) (codes : List Nat) (scores : Nat → α) :=
  codes.foldl (fun s code j => if j = code then zero else s j) scores

theorem cleared_bins (add : α → β → α) (votes : List (Nat × β)) (zero : α) :
    clearBins zero (votes.map Prod.fst) (tally add votes (fun _ => zero)) = fun _ => zero := by
  funext j
  have cleared (codes : List Nat) (s : Nat → α) :
      clearBins zero codes s j = if j ∈ codes then zero else s j := by
    induction codes generalizing s with
    | nil => simp [clearBins]
    | cons c tail ih =>
      rw [clearBins, List.foldl_cons, ← clearBins, ih]
      by_cases h : j ∈ tail <;> simp [h]
  rw [cleared]
  split
  · rfl
  · exact untouched_bin _ _ _ _ (by assumption)

-- For integer weight units the ordered updates also agree with the
-- direct sum model in Baselines. The choice proof itself needs only the
-- comparisons and the zeros at untouched positions.
theorem integer_tally (votes : List (Nat × Int)) (j : Nat) :
    tally (· + ·) votes (fun _ => 0) j = Baselines.voteScore votes j := by
  suffices h : ∀ init : Nat → Int,
      tally (· + ·) votes init j = init j + Baselines.voteScore votes j by
    simpa using h (fun _ => 0)
  induction votes with
  | nil => simp [tally, Baselines.voteScore]
  | cons p tail ih =>
    intro init
    rw [tally, List.foldl_cons, ← tally, ih]
    obtain ⟨code, w⟩ := p
    by_cases eq : j = code
    · simp [Baselines.voteScore, eq, Int.add_assoc]
    · simp [Baselines.voteScore, eq, Ne.symm eq]

-- Reuse one scratch row for a batch. Each output is as if we had
-- accumulated that row alone and scanned every eligible class in order.
abbrev Votes := List (Nat × Int)
def batch (add : Int → Int → Int) : List Votes → (Nat → Int) → List Nat
  | [], _ => []
  | row :: rows, scratch =>
    let scores := tally add row scratch
    let codes := row.map Prod.fst
    choose scores codes :: batch add rows (clearBins 0 codes scores)

theorem hard_batch (add : Int → Int → Int) (rows : List Votes)
    (nonempty : ∀ row ∈ rows, row ≠ []) :
    batch add rows (fun _ => 0) =
      rows.map fun row => Selection.bestIndex (tally add row (fun _ => 0))
        (lastCode (row.map Prod.fst) + 1) := by
  induction rows with
  | nil => rfl
  | cons row rows ih =>
    have filled : row.map Prod.fst ≠ [] := by simpa using nonempty row List.mem_cons_self
    rw [batch, cleared_bins, List.map_cons, ih (fun r h => nonempty r (List.mem_cons_of_mem _ h))]
    rw [hard_search _ _ filled (fun j h => untouched_bin _ _ _ j h)]

end Voting
