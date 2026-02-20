import cv2
import numpy as np
import random


class PuzzleUI:
    """
    Manages the jigsaw-style puzzle grid.
    The puzzle is drawn on an 800x800 canvas regardless of the original image size.
    Pieces are swapped by clicking and dragging with the mouse.
    """

    CANVAS = 800  # fixed window size in pixels

    def __init__(self, img, grid_size=3):
        self.grid_size = grid_size
        self.canvas = self.CANVAS

        # Resize source image to fill the canvas
        self.img = cv2.resize(img, (self.canvas, self.canvas))

        self.ph = self.canvas // grid_size   # piece height
        self.pw = self.canvas // grid_size   # piece width

        self.pieces = self._split()
        self.n = len(self.pieces)            # grid_size * grid_size

        # Shuffle – keep shuffling until actually different from solved
        self.order = list(range(self.n))
        while self.order == list(range(self.n)):
            random.shuffle(self.order)

        self.dragging   = False
        self.drag_idx   = None
        self.mouse_x    = 0
        self.mouse_y    = 0
        self.offset     = (0, 0)

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _split(self):
        """Cut self.img into grid_size x grid_size equal pieces."""
        pieces = []
        for r in range(self.grid_size):
            for c in range(self.grid_size):
                y0, y1 = r * self.ph, (r + 1) * self.ph
                x0, x1 = c * self.pw, (c + 1) * self.pw
                pieces.append(self.img[y0:y1, x0:x1].copy())
        return pieces

    def _idx_at(self, x, y):
        """Return the flat piece index at pixel position (x, y), or None."""
        col = x // self.pw
        row = y // self.ph
        if 0 <= col < self.grid_size and 0 <= row < self.grid_size:
            return row * self.grid_size + col
        return None

    # ------------------------------------------------------------------
    # Mouse callback (registered externally)
    # ------------------------------------------------------------------

    def mouse_event(self, event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            idx = self._idx_at(x, y)
            if idx is not None:
                self.dragging = True
                self.drag_idx = idx
                col = x // self.pw
                row = y // self.ph
                self.offset = (x - col * self.pw, y - row * self.ph)

        elif event == cv2.EVENT_MOUSEMOVE:
            self.mouse_x, self.mouse_y = x, y

        elif event == cv2.EVENT_LBUTTONUP:
            if self.dragging:
                drop_idx = self._idx_at(x, y)
                if drop_idx is not None and drop_idx != self.drag_idx:
                    # Swap in order list
                    i, j = self.drag_idx, drop_idx
                    self.order[i], self.order[j] = self.order[j], self.order[i]
                self.dragging = False
                self.drag_idx = None

    # ------------------------------------------------------------------
    # Render + solved check
    # ------------------------------------------------------------------

    def show(self, window_name="Puzzle"):
        """
        Draw the current board to an 800x800 canvas, display it.
        Returns True if the puzzle is solved.
        """
        canvas = np.full((self.canvas, self.canvas, 3), 30, dtype=np.uint8)  # dark bg

        for flat_idx in range(self.n):
            piece_id = self.order[flat_idx]

            # Skip the piece currently being dragged
            if self.dragging and flat_idx == self.drag_idx:
                continue

            row = flat_idx // self.grid_size
            col = flat_idx % self.grid_size
            y0, x0 = row * self.ph, col * self.pw

            canvas[y0:y0 + self.ph, x0:x0 + self.pw] = self.pieces[piece_id]

            # Draw grid border
            cv2.rectangle(canvas, (x0, y0),
                          (x0 + self.pw - 1, y0 + self.ph - 1),
                          (80, 80, 80), 1)

        # Draw floating dragged piece
        if self.dragging and self.drag_idx is not None:
            piece_id = self.order[self.drag_idx]
            piece    = self.pieces[piece_id]
            dx = self.mouse_x - self.offset[0]
            dy = self.mouse_y - self.offset[1]

            # Clamp so piece stays inside canvas
            dx = max(0, min(dx, self.canvas - self.pw))
            dy = max(0, min(dy, self.canvas - self.ph))

            # Slight blue highlight
            highlight = piece.copy()
            cv2.rectangle(highlight, (0, 0), (self.pw - 1, self.ph - 1),
                          (0, 220, 255), 3)

            canvas[dy:dy + self.ph, dx:dx + self.pw] = highlight

        cv2.imshow(window_name, canvas)

        # Solved when order equals [0,1,2,…,n-1]
        return self.order == list(range(self.n))
