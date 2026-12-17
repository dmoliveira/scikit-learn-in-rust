import CrossFit
import PathWinners

namespace WindowGrid

open PathWinners (Cell grid grid_positions grid_order Earlier)

-- The same row-major layout describes origins in one image, interleaved
-- channels of a scanline and the patch rows belonging to one batch.
def split (width i : Nat) : Cell := (i / width, i % width)
def offset (width : Nat) (p : Cell) := p.1 * width + p.2

variable {n width i j : Nat} {A : Type}

theorem address (row : i < n) (col : j < width) :
    i * width + j < n * width ∧ split width (i * width + j) = (i,j) := by
  refine ⟨(CrossFit.member_column n width i j row col).1, ?_⟩
  rw [split, Nat.mul_comm i, Nat.mul_add_div (by omega : 0 < width),
    Nat.div_eq_of_lt col, Nat.mul_add_mod, Nat.mod_eq_of_lt col, Nat.add_zero]

theorem split_inside (valid : i < n * width) :
    split width i ∈ grid n width ∧ offset width (split width i) = i := by
  have pos : 0 < width := Nat.pos_of_ne_zero (fun h => by simp [h] at valid)
  rw [grid_positions]
  exact ⟨⟨(Nat.div_lt_iff_lt_mul pos).mpr valid, Nat.mod_lt _ pos⟩, by
    simp only [offset, split, Nat.mul_comm (i / width), Nat.div_add_mod]⟩

theorem grid_scan (n width : Nat) :
    (List.range (n * width)).map (split width) = grid n width := by
  induction n with
  | zero => simp [grid]
  | succ n ih =>
    rw [Nat.succ_mul, List.range_add, List.map_append, ih]
    have row : ((List.range width).map (n * width + ·)).map (split width) =
        (List.range width).map (n, ·) := by
      rw [List.map_map]
      exact List.map_congr_left fun _ hj =>
        (address (Nat.lt_succ_self n) (List.mem_range.mp hj)).2
    rw [row]
    simp [grid, List.range_succ (n := n)]

theorem grid_at (row : i < n) (col : j < width) :
    (grid n width)[i * width + j]? = some (i,j) := by
  obtain ⟨room, decode⟩ := address row col
  rw [← grid_scan, List.getElem?_map, List.getElem?_range room, Option.map_some, decode]

-- Interpret the output of nested loops without assuming anything about
-- repeated payloads. Sampling with replacement may revisit an origin.
def emit (n width : Nat) (f : Nat → Nat → A) :=
  (List.range n).flatMap fun a => (List.range width).map (f a)

theorem emitted (n width : Nat) (f : Nat → Nat → A) :
    emit n width f = (grid n width).map (fun p => f p.1 p.2) := by
  simp [emit, grid, List.map_flatMap, Function.comp_def]

theorem block_size (n width : Nat) (f : Nat → Nat → A) :
    (emit n width f).length = n * width := by
  rw [emitted, ← grid_scan, List.length_map, List.length_map, List.length_range]

theorem block_cell (row : i < n) (col : j < width) (f : Nat → Nat → A) :
    (emit n width f)[i * width + j]? = some (f i j) := by
  rw [emitted, List.getElem?_map, grid_at row col]
  rfl

-- On one axis all windows are half-open and have positive extent.
def starts (size span : Nat) := size - span + 1

theorem last_start {size span : Nat} (fits : span ≤ size) (a : Nat) :
    a < starts size span ↔ a + span ≤ size := by unfold starts; omega

variable {height h w channels : Nat}

def origins (height width h w : Nat) :=
  let stride := starts width w
  (List.range (starts height h * stride)).map (split stride)

theorem all_origins (rows : h ≤ height) (cols : w ≤ width) :
    let ps := origins height width h w
    ps.Pairwise Earlier ∧ ∀ p, p ∈ ps ↔ p.1 + h ≤ height ∧ p.2 + w ≤ width := by
  simp only [origins, grid_scan, grid_positions, last_start rows, last_start cols]
  exact ⟨grid_order _ _, by simp⟩

theorem origin_bound (rows : h ≤ height) (cols : w ≤ width)
    (valid : i < starts height h * starts width w) :
    let p := split (starts width w) i
    p.1 + h ≤ height ∧ p.2 + w ≤ width := by
  apply ((all_origins rows cols).2 _).mp
  exact List.mem_map_of_mem (List.mem_range.mpr valid)

-- Each input row stores width * channels numbers. One contiguous run
-- contributes w * channels numbers, even when there are many channels.
def patch (image : Nat → Nat → A) (h w channels : Nat) (p : Cell) :=
  emit h (w * channels) fun r k => image (p.1 + r) (p.2 * channels + k)

theorem pixel_order (image : Nat → Nat → A) (p : Cell) (h w channels : Nat) :
    patch image h w channels p =
      (List.range h).flatMap fun r => emit w channels fun x c =>
        image (p.1 + r) ((p.2 + x) * channels + c) := by
  have row (r : Nat) :
      (List.range (w * channels)).map (fun k => image (p.1 + r) (p.2 * channels + k)) =
        emit w channels (fun x c => image (p.1 + r) ((p.2 + x) * channels + c)) := by
    rw [emitted, ← grid_scan, List.map_map]
    apply List.map_congr_left
    intro k hk
    have eq := (split_inside (List.mem_range.mp hk)).2
    unfold offset at eq
    simp only [Function.comp_apply, Nat.add_mul, Nat.add_assoc, eq]
  simp only [patch, emit, row]

theorem patch_cell (image : Nat → Nat → A) (p : Cell) (dy : i < h)
    (dx : j < w) {c : Nat} (band : c < channels) :
    (patch image h w channels p)[(i * w + j) * channels + c]? =
      some (image (p.1 + i) ((p.2 + j) * channels + c)) := by
  have hit := block_cell dy (address dx band).1
    (fun r k => image (p.1 + r) (p.2 * channels + k))
  simpa only [patch, Nat.add_mul, Nat.mul_assoc, Nat.add_assoc] using hit

theorem scanline_bounds {p : Cell} (top : p.1 + h ≤ height) (left : p.2 + w ≤ width)
    (dy : i < h) (entry : j < w * channels) :
    p.1 + i < height ∧ p.2 * channels + j < width * channels := by
  have bound := Nat.mul_le_mul_right channels left
  rw [Nat.add_mul] at bound
  omega

theorem allocation_factors (rows : h ≤ height) (cols : w ≤ width)
    (rh : 0 < h) (cw : 0 < w) (bands : 0 < channels) :
    starts height h * starts width w ≤ height * (width * channels) ∧
      h * (w * channels) ≤ height * (width * channels) := by
  have large : width ≤ width * channels := by
    simpa using Nat.mul_le_mul_left width bands
  unfold starts
  exact ⟨Nat.mul_le_mul (by omega) (by omega), Nat.mul_le_mul rows (Nat.mul_le_mul_right _ cols)⟩

-- A vector reservation checks the product as well as both individual
-- factors. The language allocator can still decline an in-range request.
theorem storage_budget (limit count : Nat) (rh : 0 < h) (cw : 0 < w) (bands : 0 < channels) :
    count ≤ limit / 8 / channels / w / h ↔ count * (h * (w * channels)) * 8 ≤ limit := by
  rw [Nat.le_div_iff_mul_le rh, Nat.le_div_iff_mul_le cw, Nat.le_div_iff_mul_le bands,
    Nat.le_div_iff_mul_le (by decide)]
  simp only [Nat.mul_assoc]

-- The random draws are supplied as one vertical and one horizontal
-- vector per image. Draws can coincide, even under a full-size cap.
def draws (cols : Nat) (ys xs : List Nat) := (ys.zip xs).map (offset cols)

theorem drawn_position {ys xs : List Nat} {k : Nat} (y : ys[k]? = some i) (x : xs[k]? = some j)
    (row : i < n) (col : j < width) :
    (draws width ys xs)[k]? = some (i * width + j) ∧
      (grid n width)[i * width + j]? = some (i,j) := by
  obtain ⟨iy, ey⟩ := List.getElem?_eq_some_iff.mp y
  obtain ⟨ix, ex⟩ := List.getElem?_eq_some_iff.mp x
  have inside : k < (ys.zip xs).length := by rw [List.length_zip]; omega
  refine ⟨?_, grid_at row col⟩
  rw [draws, List.getElem?_map, List.getElem?_eq_getElem inside, List.getElem_zip, ey, ex]
  rfl

theorem selected_patch (image : Nat → Nat → A) (h w channels : Nat)
    {ids : List Nat} {k : Nat} (hit : ids[k]? = some i) (valid : i < n * width) :
    let read := patch image h w channels
    (ids.map (read ∘ split width))[k]? = ((grid n width).map read)[i]? := by
  simp [← grid_scan, hit, List.getElem?_range valid]

end WindowGrid
