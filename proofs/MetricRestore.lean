import BranchLayout
import CheckpointRead
import RankGuard
import ThresholdSweep

namespace MetricRestore

open CheckpointRead

variable {A : Type} {hint : Option Nat} {bits w rank limit size : Nat}

-- The field is decoded before checking the relationships between fields,
-- regardless of which came first. Assume the format supplies the required
-- fields once and decodes their primitive types successfully.
theorem postcheck {xs : List A} (honest : Honest hint xs) (ok : A → Bool)
    (lo cap : Nat) (post : List A → Bool) :
    (read ok lo cap hint xs).output.any post = true ↔
      lo ≤ xs.length ∧ xs.length ≤ cap ∧ (∀ x ∈ xs, ok x = true) ∧ post xs = true := by
  rw [hint_irrelevant ok lo cap honest]
  simp [Option.any_eq_true, decoded]
  grind

section Errors

open RankBits RankGuard

variable {raw : List Bits} {n : BitVec bits}

def errors (hint : Option Nat) (w rank : Nat) (n : BitVec bits) (raw : List Bits) :=
  (read admit 0 65536 hint raw).output.any fun xs =>
    xs.length == min n.toNat w && decide (1 ≤ w ∧ w ≤ 65536 ∧ 1 ≤ rank ∧ rank ≤ w)

theorem rank_guard (honest : Honest hint raw) :
    errors hint w rank n raw = true ↔ HeapStream.Valid w rank ∧ accepts w n raw = true := by
  rw [errors, postcheck honest]
  simp only [accepts, Bool.and_eq_true, List.all_eq_true, beq_iff_eq, decide_eq_true_eq]
  constructor
  · rintro ⟨_, _, ok, count, _, high, pos, inside⟩
    exact ⟨⟨pos, inside, high⟩, ok, count⟩
  · rintro ⟨⟨pos, inside, high⟩, ok, count⟩
    exact ⟨Nat.zero_le _, by omega, ok, count, by omega, high, pos, inside⟩

theorem rank_history (honest : Honest hint raw) :
    errors hint w rank n raw = true ↔ HeapStream.Valid w rank ∧
      ∃ history, Clean history ∧ history.length = n.toNat ∧ suffix w history = raw := by
  rw [rank_guard honest, checkpoint_iff]

-- Follow either index from the actual chronological buffer, not from
-- the arbitrary padding in a feasibility witness.
theorem rank_continuation (word : 0 < bits) (honest : Honest hint raw)
    (loaded : errors hint w rank n raw = true) (later : List Bits) :
    let keys := raw.map encode
    heap w rank n (HeapStream.load rank keys) later = result w rank n raw later ∧
    flat w rank n (keys, RollingOrder.sorted keys) later = result w rank n raw later := by
  obtain ⟨valid, ok⟩ := (rank_guard honest).mp loaded
  exact restart word valid ok later

theorem saved_errors (word : 0 < bits) (valid : HeapStream.Valid w rank) (xs : List Bits) :
    let first := xs.foldl (tick (HeapStream.step w rank)) (0#bits, HeapStream.empty)
    let saved := (HeapStream.errors first.2).map decode
    ∀ h, Honest h saved → errors h w rank first.1 saved = true ∧
      (read admit 0 65536 h saved).decodes = min first.1.toNat w := by
  intro first saved h honest
  have ok : accepts w first.1 saved = true := (save_continue word valid xs []).1
  refine ⟨(rank_guard honest).mpr ⟨valid, ok⟩, ?_⟩
  simp only [accepts, Bool.and_eq_true, List.all_eq_true, beq_iff_eq] at ok
  have high : saved.length ≤ 65536 := by rw [ok.2]; exact Nat.le_trans (Nat.min_le_right _ _) valid.limit
  have fit : h.getD 0 ≤ 65536 := by rcases honest with rfl | rfl <;> simp [high]
  rw [exact_end ok.1 fit (Nat.zero_le _) high]
  exact ok.2

end Errors

section Levels

open ThresholdSweep

-- Serialized ranking levels contain (negatives, positives), in ascending
-- score order. Rust checked-adds the interleaved counts, not two totals.
abbrev Counts := List (Nat × Nat)
variable {pairs : Counts}

def table (pairs : Counts) : Table := fun i y =>
  let p := pairs[i]?.getD (0, 0)
  if y then p.2 else p.1

def interleaved (pairs : Counts) := pairs.flatMap fun p => [p.1, p.2]

theorem class_total (pairs : Counts) (y : Bool) :
    total (table pairs) pairs.length y =
      (pairs.map fun p => if y then p.2 else p.1).sum := by
  unfold total
  apply congrArg List.sum
  apply List.ext_getElem (by simp)
  intro i _ hi
  have inside : i < pairs.length := by simpa using hi
  simp [table, List.getElem?_eq_getElem inside]

theorem flattened (pairs : Counts) :
    (interleaved pairs).sum = total (table pairs) pairs.length false +
      total (table pairs) pairs.length true := by
  rw [class_total, class_total]
  induction pairs with
  | nil => rfl
  | cons p ps ih => simp [interleaved] at ih ⊢; omega

theorem checked_total (bound : size ≤ limit) (pairs : Counts) :
    BranchLayout.advance limit 0 (interleaved pairs) = some size ↔
      ∃ rows, Represents pairs.length (table pairs) rows ∧ rows.length = size := by
  rw [BranchLayout.width_budget _ _ _ (Nat.zero_le _), Nat.zero_add, flattened,
    ← checkpoint_iff]
  split <;> simp <;> omega

def ranking (hint : Option Nat) (limit size : Nat) (pairs : Counts) :=
  (read (fun _ => true) 1 65536 hint pairs).output.any fun ps =>
    BranchLayout.advance limit 0 (interleaved ps) == some size

theorem ranking_history (honest : Honest hint pairs) (bound : size ≤ limit) :
    ranking hint limit size pairs = true ↔
      1 ≤ pairs.length ∧ pairs.length ≤ 65536 ∧
        ∃ rows, Represents pairs.length (table pairs) rows ∧ rows.length = size := by
  rw [ranking, postcheck honest]
  simp [checked_total bound]

theorem ranking_thresholds (honest : Honest hint pairs) (bound : size ≤ limit)
    (loaded : ranking hint limit size pairs = true) :
    ∃ rows, rows.length = size ∧ Represents pairs.length (table pairs) rows ∧
      iterator (table pairs) pairs.length size =
        (observed rows pairs.length).map (recount rows) := by
  obtain ⟨_, _, rows, rep, eq⟩ := (ranking_history honest bound).mp loaded
  exact ⟨rows, eq, rep, eq ▸ iterator_recount rep⟩

end Levels

section Bins

open ThresholdSweep Streaming

-- The calibration loader instead checks (count, positives), subtracting
-- each count from the remaining rows. Only the discrete projection is
-- considered here. Probability support, corrections and loss bounds are
-- additional checks on the original payload.
def spend : Nat → Counts → Option Nat
  | n, [] => some n
  | n, (count, pos) :: bins =>
    if count ≤ n ∧ pos ≤ count then spend (n-count) bins else none

theorem remainder (bins : Counts) (size left : Nat) :
    spend size bins = some left ↔
      (bins.map Prod.fst).sum + left = size ∧ ∀ p ∈ bins, p.2 ≤ p.1 := by
  induction bins generalizing size with
  | nil => simp [spend, eq_comm]
  | cons p ps ih =>
    obtain ⟨count, pos⟩ := p
    rw [spend]
    split <;> simp [ih] <;> grind

def classes (bins : Counts) := bins.map fun p => (p.1 - p.2, p.2)

theorem bin_rows {bins : Counts} (bound : ∀ p ∈ bins, p.2 ≤ p.1) :
    (interleaved (classes bins)).sum = (bins.map Prod.fst).sum := by
  induction bins with
  | nil => rfl
  | cons p ps ih =>
    obtain ⟨le, rest⟩ := List.forall_mem_cons.mp bound
    have smaller := ih rest
    simp [classes, interleaved, ← Nat.add_assoc, Nat.sub_add_cancel le] at smaller ⊢
    rw [smaller]

def Binned (bins : Counts) (rows : Rows) :=
  Fits bins.length rows ∧ ∀ i (inside : i < bins.length),
    bins[i] = (levelCount rows i false + levelCount rows i true, levelCount rows i true)

theorem bin_classes (bins : Counts) (rows : Rows) :
    Binned bins rows ↔
      (∀ p ∈ bins, p.2 ≤ p.1) ∧ Represents (classes bins).length (table (classes bins)) rows := by
  simp only [Binned, Represents, classes, List.length_map]
  constructor
  · rintro ⟨fits, hit⟩
    refine ⟨?_, fits, ?_⟩
    · intro p hp
      obtain ⟨i, inside, rfl⟩ := List.mem_iff_getElem.mp hp
      rw [hit i inside]
      simp
    · intro i inside y
      cases y <;> simp [table, List.getElem?_eq_getElem inside, hit i inside]
  · rintro ⟨bound, fits, hit⟩
    refine ⟨fits, ?_⟩
    intro i inside
    have le := bound _ (List.getElem_mem inside)
    have neg := hit i inside false
    have pos := hit i inside true
    simp [table, List.getElem?_eq_getElem inside] at neg pos
    exact Prod.ext (by dsimp; omega) pos

theorem spend_iff (bins : Counts) (size : Nat) :
    spend size bins = some 0 ↔ ∃ rows, Binned bins rows ∧ rows.length = size := by
  rw [remainder, Nat.add_zero]
  constructor
  · rintro ⟨count, bound⟩
    rw [← bin_rows bound, flattened, checkpoint_iff] at count
    obtain ⟨rows, rep, len⟩ := count
    exact ⟨rows, (bin_classes ..).mpr ⟨bound, rep⟩, len⟩
  · rintro ⟨rows, ok, rfl⟩
    obtain ⟨bound, rep⟩ := (bin_classes ..).mp ok
    rw [← bin_rows bound, flattened, total_rows rep]
    exact ⟨rfl, bound⟩

def calibration (hint : Option Nat) (size : Nat) (bins : Counts) :=
  (read (fun _ => true) 0 65536 hint bins).output.any fun bs =>
    !bs.isEmpty && spend size bs == some 0

theorem calibration_history {bins : Counts} (honest : Honest hint bins) :
    calibration hint size bins = true ↔
      1 ≤ bins.length ∧ bins.length ≤ 65536 ∧ ∃ rows, Binned bins rows ∧ rows.length = size := by
  rw [calibration, postcheck honest]
  simp [spend_iff, ← List.length_eq_zero_iff]
  grind

end Bins

end MetricRestore
