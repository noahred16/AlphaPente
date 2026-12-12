// 19x19 Pente opening-book builder. The WASM PenteGame (same module as the
// 5x5 demo) enforces the actual rules locally - alternating turns, captures,
// 5-in-a-row - while the backend book API (api/routers/book.py) supplies
// candidate-move stats for the current position and owns queuing MCTS
// searches into book_db.
const BOARD_SIZE = 19;
const CENTER = Math.floor(BOARD_SIZE / 2); // 9 -> "K10", Pente's forced first move
// Same host the page itself was loaded from (not a hardcoded "localhost") so
// this still reaches the API when the frontend is opened from another
// machine, e.g. over Tailscale - only the port differs from the page's own.
const API_BASE = `${window.location.protocol}//${window.location.hostname}:8000`;
const POLL_INTERVAL_MS = 15000;

const QUEUED_STORAGE_KEY = 'pente-book-queued-moves';
const DEEPENING_STORAGE_KEY = 'pente-book-deepening-moves';
const LEVEL_STORAGE_KEY = 'pente-book-search-level';
const EXPAND_LIMIT_STORAGE_KEY = 'pente-book-expand-limit';
const TACTICAL_HINTS_STORAGE_KEY = 'pente-book-tactical-hints';
const STARRED_STORAGE_KEY = 'pente-book-starred-games';

// A small inline-SVG icon set (stroke-based, feather-icons style, sized via
// the shared .icon class in style.css) so every button in the toolbar and
// moves table draws from one consistent icon family rather than a mix of
// plain-text arrows and platform-rendered emoji (✕/✨/🗑/★, whose actual
// glyph varies by OS/browser font). Only the two with a meaningfully
// "filled" look (star, sparkles) add the icon-filled class - a plain
// fill="currentColor" attribute doesn't work here, since .icon's own
// fill: none is a CSS rule and beats a presentation attribute.
// Every other icon just inherits .icon's own stroke/fill defaults.
const ICONS = {
  close: '<svg class="icon" viewBox="0 0 24 24"><line x1="18" y1="6" x2="6" y2="18"/><line x1="6" y1="6" x2="18" y2="18"/></svg>',
  arrowLeft: '<svg class="icon" viewBox="0 0 24 24"><polyline points="15 18 9 12 15 6"/></svg>',
  arrowRight: '<svg class="icon" viewBox="0 0 24 24"><polyline points="9 18 15 12 9 6"/></svg>',
  refresh: '<svg class="icon" viewBox="0 0 24 24"><polyline points="23 4 23 10 17 10"/><polyline points="1 20 1 14 7 14"/><path d="M3.51 9a9 9 0 0 1 14.85-3.36L23 10M1 14l4.64 4.36A9 9 0 0 0 20.49 15"/></svg>',
  starOutline: '<svg class="icon" viewBox="0 0 24 24"><polygon points="12 2 15.09 8.26 22 9.27 17 14.14 18.18 21.02 12 17.77 5.82 21.02 7 14.14 2 9.27 8.91 8.26 12 2"/></svg>',
  starFilled: '<svg class="icon icon-filled" viewBox="0 0 24 24"><polygon points="12 2 15.09 8.26 22 9.27 17 14.14 18.18 21.02 12 17.77 5.82 21.02 7 14.14 2 9.27 8.91 8.26 12 2"/></svg>',
  sparkles: '<svg class="icon icon-filled" viewBox="0 0 24 24"><path d="M12 2l1.8 5.4L19 9l-5.2 1.6L12 16l-1.8-5.4L5 9l5.2-1.6z"/><path d="M19 3l.7 2 2 .7-2 .7-.7 2-.7-2-2-.7 2-.7z"/><path d="M5 16l.6 1.8 1.8.6-1.8.6L5 21l-.6-1.8-1.8-.6 1.8-.6z"/></svg>',
  settings: '<svg class="icon" viewBox="0 0 24 24"><circle cx="12" cy="12" r="3"/><path d="M19.4 15a1.65 1.65 0 0 0 .33 1.82l.06.06a2 2 0 1 1-2.83 2.83l-.06-.06a1.65 1.65 0 0 0-1.82-.33 1.65 1.65 0 0 0-1 1.51V21a2 2 0 0 1-4 0v-.09A1.65 1.65 0 0 0 9 19.4a1.65 1.65 0 0 0-1.82.33l-.06.06a2 2 0 1 1-2.83-2.83l.06-.06a1.65 1.65 0 0 0 .33-1.82 1.65 1.65 0 0 0-1.51-1H3a2 2 0 0 1 0-4h.09A1.65 1.65 0 0 0 4.6 9a1.65 1.65 0 0 0-.33-1.82l-.06-.06a2 2 0 1 1 2.83-2.83l.06.06a1.65 1.65 0 0 0 1.82.33H9a1.65 1.65 0 0 0 1-1.51V3a2 2 0 0 1 4 0v.09a1.65 1.65 0 0 0 1 1.51 1.65 1.65 0 0 0 1.82-.33l.06-.06a2 2 0 1 1 2.83 2.83l-.06.06a1.65 1.65 0 0 0-.33 1.82V9a1.65 1.65 0 0 0 1.51 1H21a2 2 0 0 1 0 4h-.09a1.65 1.65 0 0 0-1.51 1z"/></svg>',
  trash: '<svg class="icon" viewBox="0 0 24 24"><polyline points="3 6 5 6 21 6"/><path d="M19 6l-1 14a2 2 0 0 1-2 2H8a2 2 0 0 1-2-2L5 6m5 0V4a2 2 0 0 1 2-2h0a2 2 0 0 1 2 2v2"/><line x1="10" y1="11" x2="10" y2="17"/><line x1="14" y1="11" x2="14" y2="17"/></svg>',
};

// Mirrors api/tasks/book.py's SEARCH_LEVEL_ITERATIONS exactly (same hardcoded
// values, same reasoning) - every targetVisits/childTargetVisits the backend
// ever hands back is exactly one of these numbers (or null, for a position
// that's never been evaluated), so labeling one back into "Fast"/"Medium"/
// "Deep"/"Max" (see levelLabel) is a plain reverse lookup, not a guess.
const SEARCH_LEVEL_ITERATIONS = {
  VERY_FAST: 200_000,
  FAST: 2_000_000,
  MEDIUM: 9_000_000,
  DEEP: 900_000_000,
  MAX: 999_000_000,
  // NN levels run the NN evaluator at far fewer iterations than their
  // heuristic counterparts (the NN's own policy makes a wide, shallow
  // search stronger than a heuristic's narrow, deep one) - NN_DEEP's
  // 200,000 happens to equal VERY_FAST's own count, which is why every
  // lookup below also checks SEARCH_LEVEL_USE_NN, never iterations alone.
  NN_VERY_FAST: 10_000,
  NN_FAST: 50_000,
  NN_MEDIUM: 100_000,
  NN_DEEP: 200_000,
};

// Mirrors api/tasks/book.py's SEARCH_LEVEL_USE_NN exactly - which levels run
// with the NN evaluator rather than the heuristic one. See
// levelLabel/isDeeper/isSameLevel below for why this, not iteration count
// alone, is what actually disambiguates a level.
const SEARCH_LEVEL_USE_NN = {
  VERY_FAST: false,
  FAST: false,
  MEDIUM: false,
  DEEP: false,
  MAX: false,
  NN_VERY_FAST: true,
  NN_FAST: true,
  NN_MEDIUM: true,
  NN_DEEP: true,
};

// Mirrors api/tasks/book.py's SOLVE_LEVEL_SECONDS - the PNS proof-search
// levels, fundamentally different from every level above: a time-boxed
// attempt to PROVE the position's exact result (and either mark it
// SOLVED_WIN/SOLVED_LOSS outright or change nothing at all), not an MCTS
// iteration count. Absent from SEARCH_LEVEL_ITERATIONS/SEARCH_LEVEL_USE_NN
// on purpose - see isSolveLevel, which every lookup into those two must
// check first for a level that might be one of these instead.
const SOLVE_LEVEL_SECONDS = {
  SOLVE_2S: 2,
  SOLVE_10S: 10,
  SOLVE_30S: 30,
};

function isSolveLevel(level) {
  return Object.prototype.hasOwnProperty.call(SOLVE_LEVEL_SECONDS, level);
}

let Module, game;
let moveHistory = [];  // move strings in play order, e.g. ["K10", "L9"]; always starts with the forced center opening
let redoStack = [];    // move strings popped off by undo, replayed by redo
let bookEntry = null;  // last GET /pente/book response for the current position, or null while loading
let queuedMoves = loadQueuedMoves(); // "movesJSON|move" keys the user has queued, persisted across reloads - see queueKey()
let deepeningMoves = loadDeepeningMoves(); // same shape, for moves (or the root - see rootDeepenKey) requeued at a deeper level
let starredGames = loadStarredGames(); // positionKey(moves) -> {moves, starredAt} - see the star button/Saved Games panel
let requestToken = 0;  // guards against a stale fetch response overwriting a newer one
let pollTimer = null;
let allowedMovesBusy = false; // guards against overlapping PUT /allowed-moves calls - see addAllowedMove/removeAllowedMove
// Session-only (not persisted - a fresh load just re-polls from scratch),
// keys the same as queuedMoves: queueKey(move) entries actually observed
// with childInProgress true at some point - see loadBookEntry's queuedMoves
// pruning for why this exists (a job that finishes without ever producing a
// result, e.g. an inconclusive PNS solve - see is_solve_level - never
// becomes "expanded", so that alone can't be the signal queuedMoves prunes
// on; this lets it also prune once a job it saw start has since stopped).
let everInProgressMoves = new Set();

const boardEl = document.getElementById('board');
const statusEl = document.getElementById('status');
const capturesEl = document.getElementById('captures');
const movesBody = document.querySelector('#moves-table tbody');
const resetBtn = document.getElementById('reset');
const undoBtn = document.getElementById('undo');
const redoBtn = document.getElementById('redo');
const refreshBtn = document.getElementById('refresh');
const levelSelect = document.getElementById('level');
const settingsBtn = document.getElementById('settings-btn');
const settingsDialog = document.getElementById('settings-dialog');
const settingsCloseBtn = document.getElementById('settings-close');
const expandModeLimitRadio = document.getElementById('expand-mode-limit');
const expandModeAllRadio = document.getElementById('expand-mode-all');
const expandLimitInput = document.getElementById('expand-limit-input');
const tacticalHintsToggle = document.getElementById('tactical-hints-toggle');
const depthSearchBtn = document.getElementById('depth-search-btn');
const depthSearchBtnDefaultTitle = depthSearchBtn.title; // restored by renderDepthSearchAvailability once a SOLVE_* level is deselected
const jumpToTargetBtn = document.getElementById('jump-to-target-btn');
const queueCountEl = document.getElementById('queue-count');
const queueSummaryEl = document.getElementById('queue-summary');
const queueTableBody = document.querySelector('#queue-table tbody');
const starBtn = document.getElementById('star-btn');
const savedSummaryEl = document.getElementById('saved-summary');
const savedTableBody = document.querySelector('#saved-table tbody');

// Show each option's iteration count right in the dropdown (e.g. "Very Fast
// (0.2M)") - the same "millions" formatting the moves table itself uses for
// a searched position's own depth (see renderMovesTable's Status column),
// generated rather than hardcoded in the HTML so it can't drift out of sync
// with SEARCH_LEVEL_ITERATIONS.
for (const option of levelSelect.options) {
  const iterations = SEARCH_LEVEL_ITERATIONS[option.value];
  if (iterations != null) option.textContent += ` (${+(iterations / 1e6).toFixed(2)}M)`;
}

// The search level applied to every evaluation this tab queues from now on
// (GET's auto-queue of a freshly-seen position, and the table's Queue/Deepen
// buttons) - persisted so it survives a reload, same pattern as queuedMoves.
try {
  const savedLevel = localStorage.getItem(LEVEL_STORAGE_KEY);
  if (savedLevel && (SEARCH_LEVEL_ITERATIONS[savedLevel] || isSolveLevel(savedLevel))) levelSelect.value = savedLevel;
} catch (e) {
  // ignore - purely a convenience, not a source of truth
}
levelSelect.addEventListener('change', () => {
  try {
    localStorage.setItem(LEVEL_STORAGE_KEY, levelSelect.value);
  } catch (e) {
    // ignore
  }
  render(); // a Queue button may need to become a Deepen button (or vice versa) at the new level
});

function currentLevel() {
  return levelSelect.value;
}

settingsBtn.addEventListener('click', () => settingsDialog.classList.add('open'));
settingsCloseBtn.addEventListener('click', () => settingsDialog.classList.remove('open'));

// The "Expand" setting (api/tasks/book.py's parse_expand_limit): how many of
// a search's own ranked candidates to fold into allowedMoves, or "all" for
// no cap - see currentExpandLimit for the wire format this becomes. Typing
// into the number box implicitly selects the "limit" radio (rather than
// requiring a separate click on it first), since that's the only mode the
// box actually means anything in.
try {
  const saved = localStorage.getItem(EXPAND_LIMIT_STORAGE_KEY);
  if (saved === 'all') {
    expandModeAllRadio.checked = true;
  } else if (saved && Number.isInteger(+saved) && +saved >= 1) {
    expandModeLimitRadio.checked = true;
    expandLimitInput.value = saved;
  }
} catch (e) {
  // ignore - purely a convenience, not a source of truth
}

function saveExpandLimitSetting() {
  try {
    localStorage.setItem(EXPAND_LIMIT_STORAGE_KEY, currentExpandLimit());
  } catch (e) {
    // ignore
  }
}

expandModeLimitRadio.addEventListener('change', saveExpandLimitSetting);
expandModeAllRadio.addEventListener('change', saveExpandLimitSetting);
expandLimitInput.addEventListener('focus', () => {
  expandModeLimitRadio.checked = true;
});
expandLimitInput.addEventListener('input', () => {
  expandModeLimitRadio.checked = true;
  saveExpandLimitSetting();
});

// The wire format api/schemas/book.py's EvaluateRequest.expandLimit (and
// GET's own expandLimit query param) expect: a positive digit string, or the
// literal "all" - see api/tasks/book.py's parse_expand_limit for what each
// becomes server-side.
function currentExpandLimit() {
  if (expandModeAllRadio.checked) return 'all';
  const n = Math.max(1, Math.round(expandLimitInput.valueAsNumber) || 1);
  return String(n);
}

// Feature flag for the tactical pattern highlighting (see its own section
// below) - a pure display preference, so it's checked straight off the
// checkbox each time rather than threaded through render()'s call chain.
try {
  const saved = localStorage.getItem(TACTICAL_HINTS_STORAGE_KEY);
  if (saved != null) tacticalHintsToggle.checked = saved === 'true';
} catch (e) {
  // ignore - purely a convenience, not a source of truth
}

tacticalHintsToggle.addEventListener('change', () => {
  try {
    localStorage.setItem(TACTICAL_HINTS_STORAGE_KEY, String(tacticalHintsToggle.checked));
  } catch (e) {
    // ignore
  }
  renderBoard(); // live - no need to wait for the dialog to close or the next fetch
});

function tacticalHintsEnabled() {
  return tacticalHintsToggle.checked;
}

// Reverse-lookup a stored targetVisits back into its level name for display -
// null for a position that's never been evaluated, or (in principle, for
// data predating this feature) a targetVisits/usedNN combination that
// doesn't match any level. `usedNN` is required, not optional: NN_DEEP and
// VERY_FAST both run 200,000 iterations, so iteration count alone can't
// tell them apart - see SEARCH_LEVEL_USE_NN.
function levelLabel(targetVisits, usedNN) {
  return (
    Object.keys(SEARCH_LEVEL_ITERATIONS).find(
      level => SEARCH_LEVEL_ITERATIONS[level] === targetVisits && SEARCH_LEVEL_USE_NN[level] === !!usedNN
    ) || null
  );
}

// Whether the currently-selected level would search deeper than a position's
// last recorded targetVisits/usedNN - the condition for offering a "Deepen"
// requeue rather than just showing what's already there. A position that's
// never been evaluated (targetVisits null) isn't "deepenable" - it just
// needs a plain Queue instead.
//
// NN always counts as deeper than heuristic, regardless of iteration count:
// an NN level's own far-lower count (see SEARCH_LEVEL_ITERATIONS) reflects a
// stronger evaluator, not a shallower search, so comparing NN_FAST's 50,000
// against a heuristic Deep's 900,000,000 by count alone would call switching
// to NN a downgrade when it's actually the opposite. Switching the other way
// (heuristic selected over an NN-run position) is correspondingly never
// "deeper" - a heuristic re-run can't improve on an NN result.
function isDeeper(targetVisits, usedNN) {
  if (targetVisits == null) return false;
  const currentIsNN = SEARCH_LEVEL_USE_NN[currentLevel()];
  if (currentIsNN && !usedNN) return true;
  if (!currentIsNN && usedNN) return false;
  return SEARCH_LEVEL_ITERATIONS[currentLevel()] > targetVisits;
}

// Whether the currently-selected level is exactly what a position was last
// run at (same evaluator, same iteration count) - the condition for offering
// a plain "Re-run" (e.g. to get a fresh result at the same depth) rather
// than a "Deepen".
function isSameLevel(targetVisits, usedNN) {
  if (targetVisits == null) return false;
  return (
    SEARCH_LEVEL_USE_NN[currentLevel()] === !!usedNN && SEARCH_LEVEL_ITERATIONS[currentLevel()] === targetVisits
  );
}

// The requeue button label to offer for a position last run at
// `targetVisits`/`usedNN`, or null if the selected level offers nothing
// beyond what's already there.
//
// A SOLVE_* level always offers 'Solve', unconditionally - every caller
// here only ever reaches this once the position/move is already confirmed
// UNSOLVED (see renderMovesTable/renderStatus), and a PNS attempt is always
// worth offering on an unsolved node regardless of what targetVisits/usedNN
// (an MCTS-only idea) happen to be - unlike Deepen/Re-run, there's no
// "already at this depth" to compare against.
function rerunLabel(targetVisits, usedNN) {
  if (isSolveLevel(currentLevel())) return 'Solve';
  if (isDeeper(targetVisits, usedNN)) return 'Deepen';
  if (isSameLevel(targetVisits, usedNN)) return 'Re-run';
  return null;
}

// Real Pente: the engine's BLACK always moves first (see PenteGame::reset) -
// but this app displays the first mover as white stones instead (and the
// second mover as black), so every display of a stone/player color goes
// through here rather than assuming engine-BLACK-looks-black.
function displayColor(player) {
  return player === 1 ? 'White' : 'Black';
}

// --- Move <-> board coordinate conversion (mirrors GameUtils::parseMove/
// displayMove: column letters A-T skip 'I', rows are 1-indexed) ---
function colLetter(x) {
  let code = 'A'.charCodeAt(0) + x;
  if (code >= 'I'.charCodeAt(0)) code++;
  return String.fromCharCode(code);
}

function moveStr(x, y) {
  return colLetter(x) + (y + 1);
}

function parseMoveStr(move) {
  let code = move.charCodeAt(0);
  if (code >= 'I'.charCodeAt(0)) code--;
  return { x: code - 'A'.charCodeAt(0), y: parseInt(move.slice(1), 10) - 1 };
}

// DOM child index for board coordinate (x, y) - buildBoard lays cells out
// with row 19 (y = BOARD_SIZE - 1) at the top and row 1 (y = 0) at the
// bottom, so this flips y before the usual row-major math, rather than
// inserting cells in raw (x, y) order like a plain grid would. Every other
// lookup into boardEl.children (renderBoard, cellAt) goes through this - the
// one place that needs to know the flip, so nothing else has to.
function cellIndex(x, y) {
  return (BOARD_SIZE - 1 - y) * BOARD_SIZE + x;
}

// The board <div> for a move string - used to highlight a table row's move
// on the board while hovering its controls (see highlightCellOnHover).
function cellAt(move) {
  const { x, y } = parseMoveStr(move);
  return boardEl.children[cellIndex(x, y)];
}

// --- Board symmetry: recognizing when the CURRENT position has a residual
// symmetry, so a known candidate move's other, board-symmetric cells can be
// shown (and clicked) as the exact same choice, rather than looking like an
// unrelated empty square - see renderBoard's ghost loop and onCellClick.
// Pure client-side coordinate geometry over stones already loaded into
// `game` - no hashing, no backend round-trip. The 8 transforms mirror
// Zobrist.hpp's applySym exactly (not load-bearing here - this never
// compares against anything the backend computes - but there's no reason
// for "symmetry 5" to mean something different in two places in this
// codebase).
const SYMMETRY_COUNT = 8;
const BOARD_MAX = BOARD_SIZE - 1;

function applySym(x, y, sym) {
  switch (sym) {
    case 0: return { x, y };                             // identity
    case 1: return { x: y, y: BOARD_MAX - x };            // rot90 CW
    case 2: return { x: BOARD_MAX - x, y: BOARD_MAX - y }; // rot180
    case 3: return { x: BOARD_MAX - y, y: x };            // rot270 CW
    case 4: return { x: BOARD_MAX - x, y };               // mirror L<->R
    case 5: return { x: y, y: x };                        // mirror + rot90
    case 6: return { x, y: BOARD_MAX - y };               // mirror + rot180
    case 7: return { x: BOARD_MAX - y, y: BOARD_MAX - x }; // mirror + rot270
    default: throw new Error(`invalid symmetry ${sym}`);
  }
}

function applySymToMove(move, sym) {
  const { x, y } = parseMoveStr(move);
  const t = applySym(x, y, sym);
  return moveStr(t.x, t.y);
}

// Every stone currently on the board, as {move: player} (player: 1 engine
// BLACK, 2 engine WHITE - see game.getStoneAt). Rebuilt fresh on every call
// (cheap - at most a few dozen stones even in a long game) rather than
// cached, so it's never at risk of going stale across undo/redo/playMove
// without a dedicated invalidation hook.
function currentStones() {
  const stones = {};
  for (let y = 0; y < BOARD_SIZE; y++) {
    for (let x = 0; x < BOARD_SIZE; x++) {
      const p = game.getStoneAt(x, y);
      if (p !== 0) stones[moveStr(x, y)] = p;
    }
  }
  return stones;
}

// Which of the 8 symmetries leave `stones` (cells AND colors, not just
// occupied cells) unchanged. Identity (sym 0) always qualifies, so this
// never returns empty: a position with no extra symmetry returns just
// [0]; the forced center opening (one stone, dead center) returns all 8;
// "K10,L9" returns [0, 5] (one residual mirror - see the conversation this
// whole feature grew out of).
function stabilizerOfBoard(stones) {
  const moves = Object.keys(stones);
  const stab = [];
  for (let sym = 0; sym < SYMMETRY_COUNT; sym++) {
    if (moves.every(move => stones[applySymToMove(move, sym)] === stones[move])) stab.push(sym);
  }
  return stab;
}

// Every board cell that represents the exact same logical choice as `move`
// from the current position: `move` itself, plus every cell reached by
// applying one of the position's own stabilizing symmetries (`stab`, from
// stabilizerOfBoard) to it. Just [move] for a position with no residual
// symmetry; up to 8 cells for a fully symmetric one - fewer if `move`
// itself sits on one of the stabilizing mirror axes.
function orbitOfMove(move, stab) {
  return [...new Set(stab.map(sym => applySymToMove(move, sym)))];
}

// Highlights one or more board cells while `el` (a table row's move link or
// Queue/Deepen/Re-run button) is hovered, so it's easy to see where a move
// actually is without hunting for its ghost overlay number. `moves` is
// either a single move string or an array (e.g. a whole transposition
// orbit - see renderMovesTable's Move column) - every cell in it lights up
// together, since they're all the exact same logical choice. No mouseleave
// cleanup is needed if a click re-renders the table out from under the
// pointer - renderBoard clears every cell's `hovered` class each render.
function highlightCellOnHover(el, moves, className = 'hovered') {
  const moveList = Array.isArray(moves) ? moves : [moves];
  el.addEventListener('mouseenter', () => moveList.forEach(move => cellAt(move).classList.add(className)));
  el.addEventListener('mouseleave', () => moveList.forEach(move => cellAt(move).classList.remove(className)));
}

// Same shape the backend enforces (api/schemas/book.py's MoveStr) - guards
// against feeding a malformed move (e.g. a hand-edited URL) into game.makeMove,
// which - like the native engine behind it - doesn't itself validate input.
const MOVE_PATTERN = /^[A-HJ-T](?:[1-9]|1[0-9])$/;

// --- URL <-> game state, so a refresh (or a shared link) resumes the same
// position instead of always starting over from the forced center opening. ---
function loadMovesFromUrl() {
  const raw = new URLSearchParams(location.search).get('moves');
  return raw ? raw.split(',').filter(m => MOVE_PATTERN.test(m)) : [];
}

function syncUrl() {
  const params = new URLSearchParams();
  if (moveHistory.length) params.set('moves', moveHistory.join(','));
  // replaceState, not pushState: every move already has its own undo/redo
  // entry in-app (see moveHistory/redoStack) - there's no need for the
  // browser's own back/forward to also step through each one.
  history.replaceState(null, '', moveHistory.length ? `?${params}` : location.pathname);
}

// --- Backend book API ---
async function fetchBookEntry(moves) {
  const params = new URLSearchParams();
  moves.forEach(m => params.append('moves', m));
  // Only takes effect the first time this exact position is seen (see
  // get_book_entry's docstring) - re-evaluating an already-searched position
  // deeper is queueEvaluation's job, not GET's.
  params.set('level', currentLevel());
  params.set('expandLimit', currentExpandLimit());
  const res = await fetch(`${API_BASE}/pente/book?${params}`);
  if (!res.ok) throw new Error(`GET /pente/book failed: ${res.status}`);
  return res.json();
}

async function queueEvaluation(moves) {
  const res = await fetch(`${API_BASE}/pente/book`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ moves, level: currentLevel(), expandLimit: currentExpandLimit() }),
  });
  if (!res.ok) throw new Error(`POST /pente/book failed: ${res.status}`);
  return res.json();
}

// POST /pente/book/depth-search: unlike queueEvaluation, `moves` here is just
// where the job starts - the worker itself finds and expands the deepest,
// most-promising not-yet-searched position reachable from there (see
// api/tasks/book.py's depth_search). Queuing several of these in a row
// (clicking the button again before the last one finishes) naturally walks
// further down the same line each time - see that task's own docstring.
async function queueDepthSearch(moves, level) {
  const res = await fetch(`${API_BASE}/pente/book/depth-search`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ moves, level, expandLimit: currentExpandLimit() }),
  });
  if (!res.ok) throw new Error(`POST /pente/book/depth-search failed: ${res.status}`);
  return res.json();
}

// GET /pente/book/depth-search/target: read-only - where a Depth Solve
// queued right now, at `level`, would actually land (see
// kv_store.find_deepest_promising_leaf_display) - for the "jump to it"
// button, which never dispatches a job itself.
async function fetchDepthSearchTarget(moves, level) {
  const params = new URLSearchParams({ level });
  for (const m of moves) params.append('moves', m);
  const res = await fetch(`${API_BASE}/pente/book/depth-search/target?${params}`);
  if (!res.ok) throw new Error(`GET /pente/book/depth-search/target failed: ${res.status}`);
  return res.json();
}

async function putAllowedMoves(moves, allowedMoves) {
  const res = await fetch(`${API_BASE}/pente/book/allowed-moves`, {
    method: 'PUT',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ moves, allowedMoves }),
  });
  if (!res.ok) throw new Error(`PUT /pente/book/allowed-moves failed: ${res.status}`);
  return res.json();
}

// --- Queue panel: GET /pente/book/queue is global (every evaluate_position
// job dispatched but not yet finished, across every position - see
// api/routers/book.py's get_queue), unlike the rest of this file's fetches,
// which are all scoped to whatever position is currently open - so it's
// polled on its own timer instead of piggybacking on loadBookEntry/
// startPolling. Best-effort: a hiccup here shouldn't disturb the rest of the
// page, so failures are swallowed rather than surfaced via statusEl.
async function loadQueue() {
  try {
    const res = await fetch(`${API_BASE}/pente/book/queue`);
    if (!res.ok) throw new Error(`GET /pente/book/queue failed: ${res.status}`);
    renderQueue(await res.json());
  } catch (e) {
    // ignore - the next poll will try again
  }
}

// mm:ss-free, human-scale duration: "2h 15m", "15m", or "<1m" for something
// that rounds down to nothing.
function formatDuration(seconds) {
  const totalMinutes = Math.round(seconds / 60);
  const hours = Math.floor(totalMinutes / 60);
  const minutes = totalMinutes % 60;
  if (hours > 0) return `${hours}h ${minutes}m`;
  if (minutes > 0) return `${minutes}m`;
  return '<1m';
}

// Human-scale count: "786" below 1,000, "12.3K" below 1,000,000, "1.20M" at
// or above that - for the Visits column's root-level per-move visit count
// (see renderMovesTable), which (unlike childTargetVisits' always-at-least-
// 10,000 values elsewhere) can be anywhere from single digits (an early NN
// Very Fast search) up into the hundreds of millions (Deep/Max).
function formatCount(n) {
  if (n >= 1e6) return `${+(n / 1e6).toFixed(2)}M`;
  if (n >= 1e3) {
    const thousands = +(n / 1e3).toFixed(1);
    // Rounding up to 1,000.0 (e.g. 999,950) belongs in the M tier, not "1000.0K".
    return thousands >= 1000 ? `${+(n / 1e6).toFixed(2)}M` : `${thousands}K`;
  }
  return `${n}`;
}

function formatClockTime(date) {
  return date.toLocaleTimeString([], { hour: 'numeric', minute: '2-digit' });
}

// Chains each job's own estimatedSeconds (see QueuedJob) into a running
// schedule, in queue order: the first job is assumed to be the one actually
// searching right now (there's no reliable way to tell which registry entry
// that really is - see kv_store.register_queued_job - so "starts now" is the
// best available approximation), and each later job starts exactly when the
// one ahead of it ends. A MAX job's estimatedSeconds is null (no meaningful
// ceiling to estimate against - see SEARCH_LEVEL_SECONDS) - once one of
// those is hit, its own end and every job scheduled after it become unknown
// too, not just that one job.
function scheduleQueue(jobs) {
  let cursor = 0; // seconds from now, or null once unknown
  return jobs.map(job => {
    const startSeconds = cursor;
    const endSeconds = cursor == null || job.estimatedSeconds == null ? null : cursor + job.estimatedSeconds;
    cursor = endSeconds;
    return { ...job, startSeconds, endSeconds };
  });
}

function renderQueue({ count, jobs }) {
  queueCountEl.hidden = count === 0;
  queueCountEl.textContent = `Queue: ${count}`;

  const scheduled = scheduleQueue(jobs);
  const totalSeconds = scheduled.length ? scheduled[scheduled.length - 1].endSeconds : 0;
  if (jobs.length === 0) {
    queueSummaryEl.textContent = 'Queue is empty.';
  } else if (totalSeconds == null) {
    queueSummaryEl.textContent = `${count} job${count === 1 ? '' : 's'} queued - a Max search makes the total time unknown.`;
  } else {
    const emptyAt = formatClockTime(new Date(Date.now() + totalSeconds * 1000));
    queueSummaryEl.textContent =
      `${count} job${count === 1 ? '' : 's'} queued - about ${formatDuration(totalSeconds)} total, empty around ${emptyAt}.`;
  }

  queueTableBody.innerHTML = '';
  scheduled.forEach((job, i) => {
    const row = document.createElement('tr');
    // A "SOLVE" job's own targetVisits is a time budget in seconds, not an
    // MCTS iteration count (see api/tasks/book.py's solve_position/
    // register_queued_job call) - levelLabel's reverse lookup into
    // SEARCH_LEVEL_ITERATIONS would never match it, falling through to a
    // bare, unlabeled number (e.g. "2") instead of a real level name.
    const level = job.jobType === 'SOLVE' ? `Solve ${job.targetVisits}s` : levelLabel(job.targetVisits, job.usedNN) || `${job.targetVisits}`;
    const starts = job.startSeconds == null ? '?' : job.startSeconds === 0 ? 'now' : formatClockTime(new Date(Date.now() + job.startSeconds * 1000));
    const ends = job.endSeconds == null ? '?' : formatClockTime(new Date(Date.now() + job.endSeconds * 1000));
    // Same query-string shape syncUrl() writes, so this is a plain link to
    // that exact game - not intercepted with playMove/onCellClick's usual
    // in-app handling, since it's a different position than whatever's open
    // right now; a real navigation just reloads the page onto it.
    const params = new URLSearchParams();
    params.set('moves', job.moves.join(','));
    // A DEPTH_SEARCH job's own `moves` is only where it starts, not what it's
    // actually about to search (that's only resolved once it's this job's
    // own turn - see api/tasks/book.py's depth_search) - label it as such
    // rather than implying this exact position is what's being searched.
    const movesLabel = job.jobType === 'DEPTH_SEARCH' ? `Depth solve from ${job.moves.join(' ')}` : job.moves.join(' ');
    row.innerHTML = `<td>${i + 1}</td><td><a class="move-link" href="?${params}">${movesLabel}</a></td><td>${level}</td><td>${starts}</td><td>${ends}</td>`;
    queueTableBody.appendChild(row);
  });
}

// Key identifying "this candidate move, from this position" - used to
// remember which moves the user has queued (see renderMovesTable).
function queueKey(move) {
  return JSON.stringify(moveHistory) + '|' + move;
}

// How long a local "I just clicked Queue/Deepen" flag is trusted before
// being treated as stale and dropped automatically - a safety net on top of
// clearQueueFlags's targeted clearing (on add/remove), covering anything
// that slips past that (a failed search, a dropped request, or any other
// case that leaves book_db never showing a sign of life for this move
// again - see moveState/childInProgress, the real signals this is only
// ever a stand-in for until one of them lights up). The actual gap these
// flags bridge - between clicking and the backend registering the dispatch
// - is normally well under a second now (see api/tasks/book.py's immediate
// QUEUED write), so this only needs to comfortably cover that gap under a
// real backlog, not the full duration of whatever search follows: once the
// backend registers anything at all, moveState/childInProgress take over
// and this flag stops being consulted anyway. Applied on every load *and*
// swept periodically while polling (see pruneExpiredQueueFlags) - it runs
// automatically, on any device, with no dev tools or manual "clear
// storage" step needed to recover from a stuck flag.
const QUEUE_FLAG_TTL_MS = 5 * 60 * 1000; // 5 minutes

// Queued moves persist in localStorage (not just in memory, and as a map to
// a timestamp rather than a plain set - see QUEUE_FLAG_TTL_MS) so a page
// reload doesn't forget a move was queued and offer to queue it again -
// useful since a real search can take a long time to actually start (see
// SEARCH_LEVEL_ITERATIONS in api/tasks/book.py) or finish. Falls back to an
// empty map if storage is unavailable (e.g. private browsing).
function loadQueueFlagMap(storageKey) {
  try {
    const stored = JSON.parse(localStorage.getItem(storageKey)) || {};
    const now = Date.now();
    return new Map(Object.entries(stored).filter(([, addedAt]) => now - addedAt < QUEUE_FLAG_TTL_MS));
  } catch (e) {
    return new Map();
  }
}

function saveQueueFlagMap(storageKey, map) {
  try {
    localStorage.setItem(storageKey, JSON.stringify(Object.fromEntries(map)));
  } catch (e) {
    // ignore - purely a convenience, not a source of truth
  }
}

function loadQueuedMoves() {
  return loadQueueFlagMap(QUEUED_STORAGE_KEY);
}

function saveQueuedMoves() {
  saveQueueFlagMap(QUEUED_STORAGE_KEY, queuedMoves);
}

// Same idea as queueKey/queuedMoves above, but for the CURRENT position
// itself rather than one of its candidate moves - "root" can never collide
// with a real move string, so this is always distinguishable from a
// queueKey() result.
function rootDeepenKey() {
  return JSON.stringify(moveHistory) + '|root';
}

// Moves (or the current position - see rootDeepenKey) that have been
// requeued at a deeper level than they already have a result for (see
// isDeeper). Tracked separately from queuedMoves: unlike a fresh Queue,
// deepening starts from a position that's already "expanded" (see
// moveState), so the locally-known "there's a job in flight" state needs to
// live here to keep showing that instead of a Deepen button the user could
// otherwise click again before the new result lands.
function loadDeepeningMoves() {
  return loadQueueFlagMap(DEEPENING_STORAGE_KEY);
}

function saveDeepeningMoves() {
  saveQueueFlagMap(DEEPENING_STORAGE_KEY, deepeningMoves);
}

// Sweeps both maps for anything past QUEUE_FLAG_TTL_MS - called on every
// loadBookEntry (i.e. on every load and every poll), not just at startup,
// so a flag that goes stale mid-session self-heals too, not only on the
// next reload.
function pruneExpiredQueueFlags() {
  const now = Date.now();
  for (const [map, save] of [[queuedMoves, saveQueuedMoves], [deepeningMoves, saveDeepeningMoves]]) {
    let changed = false;
    for (const [key, addedAt] of map) {
      if (now - addedAt >= QUEUE_FLAG_TTL_MS) {
        map.delete(key);
        changed = true;
      }
    }
    if (changed) save();
  }
}

// Same idea as rootDeepenKey, for the Saved Games star button - keyed by the
// position alone (no per-move distinction needed, unlike queueKey).
function positionKey(moves) {
  return JSON.stringify(moves);
}

// Starred positions, purely a per-browser bookmark list - not book data (it
// doesn't affect solved status, allowed moves, or anything the worker
// computes), so it lives here in localStorage rather than book_db: no new
// endpoint, and nothing here ever touches the one thing only the worker is
// allowed to write. positionKey(moves) -> {moves, starredAt, memo}; the move
// array is stored (not just derived from the key) so the Saved Games panel
// doesn't need to re-parse it. `memo` is a short, optional, free-text note
// set once at save time (see toggleStarred) - absent (undefined) on anything
// saved before this field existed, which renderSavedGames treats the same
// as an empty one.
function loadStarredGames() {
  try {
    return new Map(Object.entries(JSON.parse(localStorage.getItem(STARRED_STORAGE_KEY)) || {}));
  } catch (e) {
    return new Map();
  }
}

function saveStarredGames() {
  try {
    localStorage.setItem(STARRED_STORAGE_KEY, JSON.stringify(Object.fromEntries(starredGames)));
  } catch (e) {
    // ignore - purely a convenience, not a source of truth
  }
}

// The star button doubles as its own toggle - click again to unstar (see the
// module docstring's request: "the star button could act as a toggle to
// also remove"). Only asks for a memo when actually saving - unstarring
// needs no prompt. Cancelling that prompt (null, not just an empty string)
// backs out of saving altogether, same as cancelling the remove-move confirm
// dialog elsewhere in this file.
function toggleStarred() {
  const key = positionKey(moveHistory);
  if (starredGames.has(key)) {
    starredGames.delete(key);
  } else {
    const memo = prompt('Short memo for this saved position (optional):', '');
    if (memo === null) return;
    starredGames.set(key, { moves: [...moveHistory], starredAt: Date.now(), memo: memo.trim() });
  }
  saveStarredGames();
  renderStarButton();
  renderSavedGames();
}

function renderStarButton() {
  const starred = starredGames.has(positionKey(moveHistory));
  starBtn.innerHTML = starred ? ICONS.starFilled : ICONS.starOutline;
  starBtn.title = starred ? 'Remove this saved position' : 'Save this position';
}

function renderSavedGames() {
  const games = [...starredGames.values()].sort((a, b) => b.starredAt - a.starredAt);
  savedSummaryEl.innerHTML = games.length
    ? `${games.length} saved position${games.length === 1 ? '' : 's'}.`
    : `No saved positions yet - click ${ICONS.starOutline} to save one.`;

  savedTableBody.innerHTML = '';
  games.forEach((saved, i) => {
    const row = document.createElement('tr');
    // Same query-string shape syncUrl() writes, matching the queue panel's
    // own move links - a plain link to that exact game.
    const params = new URLSearchParams();
    params.set('moves', saved.moves.join(','));
    row.innerHTML = `<td>${i + 1}</td><td></td><td><a class="move-link" href="?${params}">${saved.moves.join(' ')}</a></td><td></td>`;
    // textContent, not interpolated into the innerHTML above: unlike every
    // other field in this row (validated move labels), a memo is arbitrary
    // free text someone typed into a prompt() - this avoids treating it as HTML.
    row.children[1].textContent = saved.memo || '';

    const removeBtn = document.createElement('button');
    removeBtn.className = 'remove-btn';
    removeBtn.title = 'Remove this saved position';
    removeBtn.innerHTML = ICONS.starFilled;
    removeBtn.addEventListener('click', () => {
      starredGames.delete(positionKey(saved.moves));
      saveStarredGames();
      renderStarButton();
      renderSavedGames();
    });
    row.children[3].appendChild(removeBtn);

    savedTableBody.appendChild(row);
  });
}

// Where a candidate move actually stands. `m.expanded` comes straight off
// the single GET /pente/book response - the backend computes it by looking
// up each move's own child position directly in book_db (see
// _to_book_entry's expanded_state in api/routers/book.py), so this needs no
// extra requests of its own. The locally-queued flag still fills one real
// gap in that: book_db itself never records a "QUEUED" jobStatus (only the
// Celery worker writes IN_PROGRESS, once it actually starts the job) - so a
// move can sit queued-but-not-yet-started for a while, especially behind a
// busy worker, with nothing in book_db yet to show for it.
function moveState(m) {
  if (m.expanded === 'true') return 'expanded';
  if (m.expanded === 'in progress') return 'in-progress';
  if (queuedMoves.has(queueKey(m.move))) return 'queued';
  return 'none';
}

// --- Game setup ---
// `initialMoves` (from the URL - see loadMovesFromUrl) is replayed instead of
// just the forced center opening, so a refresh or a shared link resumes the
// same position. Stops at (and drops) the first illegal move it hits - a
// stale or hand-edited URL - falling back to the plain forced opening if
// nothing in it was even replayable.
function newGame(initialMoves = []) {
  if (game) game.delete();
  game = new Module.Game(BOARD_SIZE, 1); // simulations param is unused - this Game is only used here for rule enforcement
  moveHistory = [];
  redoStack = [];
  for (const m of initialMoves) {
    const { x, y } = parseMoveStr(m);
    if (!game.makeMove(x, y)) break;
    moveHistory.push(m);
  }
  if (moveHistory.length === 0) {
    game.makeMove(CENTER, CENTER);
    moveHistory.push(moveStr(CENTER, CENTER));
  }
  buildBoard();
  loadBookEntry();
}

function buildBoard() {
  boardEl.innerHTML = '';
  boardEl.style.setProperty('--board-size', BOARD_SIZE);
  // Top-left is A19, not A1 - row 19 at the top, row 1 at the bottom (see
  // cellIndex) - so this walks y from its highest value down to 0, not up.
  for (let y = BOARD_SIZE - 1; y >= 0; y--) {
    for (let x = 0; x < BOARD_SIZE; x++) {
      const cell = document.createElement('div');
      cell.className = 'cell';
      cell.dataset.tooltip = moveStr(x, y); // CSS tooltip (see style.css) - which square this is
      cell.addEventListener('click', () => onCellClick(x, y));
      boardEl.appendChild(cell);
    }
  }
}

function replayHistory() {
  game.reset();
  for (const m of moveHistory) {
    const { x, y } = parseMoveStr(m);
    game.makeMove(x, y);
  }
}

// --- Tactical pattern highlighting: which empty cells are worth a glance
// for the side to move, computed live from the actual board rather than
// from any engine-reported prior (a flat heuristic score shared by nearly
// every "boring" move - see git history for the baseline-prior darkening
// this replaced). Applies to every empty cell on the board, regardless of
// whether the book ever expanded a search node onto it. Mirrors the
// pattern checks in PenteGame::evaluateMove (src/PenteGame.cpp) for the
// three shapes worth noticing, each counted for *both* sides: open threes
// (createOpenThreeCount/blockOpenThreeCount), four threats
// (createFiveThreatCount/blockFiveThreatCount - named there for the
// five-in-a-row they threaten, not the four stones already down), and
// captures/capture defense (captureCount/blockCaptureCount - already both
// sides in one function, see wouldCaptureOrDefend). Deliberately leaves
// out an outright immediate win (5+ already in line, for either side) -
// not one of the three shapes asked for, and this is a glance aid, not a
// replacement for the real search. All of it feeds into one flat
// highlight (see TACTICAL_HIGHLIGHT_DARKNESS) rather than a per-category
// color - same single-shade visual the old prior-based darkening used,
// just driven by real patterns instead of a heuristic score.
const LINE_DIRS = [[1, 0], [0, 1], [1, 1], [1, -1]];
const ALL_DIRS = [[0, 1], [1, 0], [1, 1], [-1, 1], [0, -1], [-1, 0], [-1, -1], [1, -1]];

function inBoard(x, y) {
  return x >= 0 && x < BOARD_SIZE && y >= 0 && y < BOARD_SIZE;
}

function hasStone(x, y, player) {
  return inBoard(x, y) && game.getStoneAt(x, y) === player;
}

function isEmptyCell(x, y) {
  return inBoard(x, y) && game.getStoneAt(x, y) === 0;
}

// Consecutive `player` stones starting one step past (x, y) in direction
// (dx, dy) - not counting (x, y) itself, which is the hypothetical move
// being tested (it may still be empty at this point).
function consecutiveOwn(player, x, y, dx, dy) {
  let count = 0;
  let px = x + dx, py = y + dy;
  while (hasStone(px, py, player)) {
    count++;
    px += dx;
    py += dy;
  }
  return count;
}

// Would placing `player`'s stone at (x, y) create (or complete) an open
// three - solid _XXX_, or one of the gapped _X_XX_/_XX_X_ shapes - in any
// of the 4 line directions? Ports PenteGame::evaluateMove's
// createOpenThreeCount patterns exactly (minus the scoring/counting).
function wouldCreateOpenThree(x, y, player) {
  const hasMy = (px, py) => hasStone(px, py, player);
  const isEmpty = isEmptyCell;
  for (const [dx, dy] of LINE_DIRS) {
    const posCount = consecutiveOwn(player, x, y, dx, dy);
    const negCount = consecutiveOwn(player, x, y, -dx, -dy);
    const total = 1 + posCount + negCount;

    // Solid open three: _ X X X _
    if (total === 3) {
      const posEndX = x + dx * (posCount + 1), posEndY = y + dy * (posCount + 1);
      const negEndX = x - dx * (negCount + 1), negEndY = y - dy * (negCount + 1);
      if (isEmpty(posEndX, posEndY) && isEmpty(negEndX, negEndY)) return true;
    }

    // Gap open three patterns (X_XX and XX_X with open ends), 6
    // orientations - same patterns as PenteGame::evaluateMove.
    if (isEmpty(x + dx, y + dy) && hasMy(x + dx * 2, y + dy * 2) && hasMy(x + dx * 3, y + dy * 3) &&
        isEmpty(x - dx, y - dy) && isEmpty(x + dx * 4, y + dy * 4)) return true;
    if (hasMy(x - dx * 2, y - dy * 2) && isEmpty(x - dx, y - dy) && hasMy(x + dx, y + dy) &&
        isEmpty(x - dx * 3, y - dy * 3) && isEmpty(x + dx * 2, y + dy * 2)) return true;
    if (hasMy(x - dx * 3, y - dy * 3) && isEmpty(x - dx * 2, y - dy * 2) && hasMy(x - dx, y - dy) &&
        isEmpty(x - dx * 4, y - dy * 4) && isEmpty(x + dx, y + dy)) return true;
    if (hasMy(x + dx, y + dy) && isEmpty(x + dx * 2, y + dy * 2) && hasMy(x + dx * 3, y + dy * 3) &&
        isEmpty(x - dx, y - dy) && isEmpty(x + dx * 4, y + dy * 4)) return true;
    if (hasMy(x - dx, y - dy) && isEmpty(x + dx, y + dy) && hasMy(x + dx * 2, y + dy * 2) &&
        isEmpty(x - dx * 2, y - dy * 2) && isEmpty(x + dx * 3, y + dy * 3)) return true;
    if (hasMy(x - dx * 3, y - dy * 3) && hasMy(x - dx * 2, y - dy * 2) && isEmpty(x - dx, y - dy) &&
        isEmpty(x - dx * 4, y - dy * 4) && isEmpty(x + dx, y + dy)) return true;
  }
  return false;
}

// Would placing `player`'s stone at (x, y) create a four threat - solid
// _XXXX_ with at least one open end, or one of the gapped _XX_XX_/
// _X_XXX_/_XXX_X_ shapes - in any of the 4 line directions? Ports
// PenteGame::evaluateMove's createFiveThreatCount patterns (minus the
// immediate 5-in-a-row win case, which isn't one of these shapes).
function wouldCreateFourThreat(x, y, player) {
  const hasMy = (px, py) => hasStone(px, py, player);
  const isEmpty = isEmptyCell;
  for (const [dx, dy] of LINE_DIRS) {
    const posCount = consecutiveOwn(player, x, y, dx, dy);
    const negCount = consecutiveOwn(player, x, y, -dx, -dy);
    const total = 1 + posCount + negCount;

    // Solid four with one open end: X X X X _ or _ X X X X
    if (total === 4) {
      const posEndX = x + dx * (posCount + 1), posEndY = y + dy * (posCount + 1);
      const negEndX = x - dx * (negCount + 1), negEndY = y - dy * (negCount + 1);
      if (isEmpty(posEndX, posEndY) || isEmpty(negEndX, negEndY)) return true;
    }

    // Gap four patterns (X X X _ X, X X _ X X, X _ X X X) - same patterns
    // as PenteGame::evaluateMove.
    if (posCount === 3 && isEmpty(x + dx * 4, y + dy * 4) && hasMy(x + dx * 5, y + dy * 5)) return true;
    if (negCount === 3 && isEmpty(x - dx * 4, y - dy * 4) && hasMy(x - dx * 5, y - dy * 5)) return true;
    if (posCount === 2 && isEmpty(x + dx * 3, y + dy * 3) && hasMy(x + dx * 4, y + dy * 4) &&
        hasMy(x + dx * 5, y + dy * 5)) return true;
    if (negCount === 2 && isEmpty(x - dx * 3, y - dy * 3) && hasMy(x - dx * 4, y - dy * 4) &&
        hasMy(x - dx * 5, y - dy * 5)) return true;
    if (posCount === 1 && isEmpty(x + dx * 2, y + dy * 2) && hasMy(x + dx * 3, y + dy * 3) &&
        hasMy(x + dx * 4, y + dy * 4) && hasMy(x + dx * 5, y + dy * 5)) return true;
    if (negCount === 1 && isEmpty(x - dx * 2, y - dy * 2) && hasMy(x - dx * 3, y - dy * 3) &&
        hasMy(x - dx * 4, y - dy * 4) && hasMy(x - dx * 5, y - dy * 5)) return true;
  }
  return false;
}

// Would placing `player`'s stone at (x, y) block an opponent's open three -
// cap one open end of their existing solid _OOO_, or fill the gap of one
// of their gapped O_OO/OO_O threes - in any of the 4 line directions?
// Ports PenteGame::evaluateMove's blockOpenThreeCount patterns exactly.
// Structurally different from wouldCreateOpenThree, not just the same
// check with the other player's stones: an open three needs both ends
// open, so *blocking* one only ever needs to look at one side at a time.
function wouldBlockOpenThree(x, y, player) {
  const opponent = player === 1 ? 2 : 1;
  const hasOpp = (px, py) => hasStone(px, py, opponent);
  const isEmpty = isEmptyCell;
  for (const [dx, dy] of LINE_DIRS) {
    const oppPosCount = consecutiveOwn(opponent, x, y, dx, dy);
    const oppNegCount = consecutiveOwn(opponent, x, y, -dx, -dy);

    // Block opponent's solid open three: P O O O _ or _ O O O P
    if (oppPosCount === 3 && isEmpty(x + dx * 4, y + dy * 4)) return true;
    if (oppNegCount === 3 && isEmpty(x - dx * 4, y - dy * 4)) return true;

    // Block opponent's gap open three (O_OO and OO_O), 4 orientations -
    // same patterns as PenteGame::evaluateMove.
    if (hasOpp(x + dx, y + dy) && isEmpty(x + dx * 2, y + dy * 2) && hasOpp(x + dx * 3, y + dy * 3) &&
        hasOpp(x + dx * 4, y + dy * 4) && isEmpty(x + dx * 5, y + dy * 5)) return true;
    if (hasOpp(x - dx, y - dy) && isEmpty(x - dx * 2, y - dy * 2) && hasOpp(x - dx * 3, y - dy * 3) &&
        hasOpp(x - dx * 4, y - dy * 4) && isEmpty(x - dx * 5, y - dy * 5)) return true;
    if (hasOpp(x + dx, y + dy) && hasOpp(x + dx * 2, y + dy * 2) && isEmpty(x + dx * 3, y + dy * 3) &&
        hasOpp(x + dx * 4, y + dy * 4) && isEmpty(x + dx * 5, y + dy * 5)) return true;
    if (hasOpp(x - dx, y - dy) && hasOpp(x - dx * 2, y - dy * 2) && isEmpty(x - dx * 3, y - dy * 3) &&
        hasOpp(x - dx * 4, y - dy * 4) && isEmpty(x - dx * 5, y - dy * 5)) return true;
  }
  return false;
}

// Would placing `player`'s stone at (x, y) block an opponent's four threat
// - cap their already-solid _OOOO_, or fill the gap of one of their
// gapped OOO_O/OO_OO/O_OOO fours - in any of the 4 line directions? Ports
// PenteGame::evaluateMove's blockFiveThreatCount patterns, minus an
// immediate opponent win (oppTotal >= 5 there - not one of these shapes,
// see wouldCreateFourThreat's own note) and 2 of its 8 gap checks
// (the "position 2" ones) which are unreachable in the source itself -
// each requires a count of 0 in the same direction it then checks
// hasOpp on, which can never both be true.
function wouldBlockFourThreat(x, y, player) {
  const opponent = player === 1 ? 2 : 1;
  const hasOpp = (px, py) => hasStone(px, py, opponent);
  const isEmpty = isEmptyCell;
  for (const [dx, dy] of LINE_DIRS) {
    const oppPosCount = consecutiveOwn(opponent, x, y, dx, dy);
    const oppNegCount = consecutiveOwn(opponent, x, y, -dx, -dy);

    // Blocking solid four: O O O O P or P O O O O
    if (oppPosCount === 4) return true;
    if (oppNegCount === 4) return true;

    // Block O O O _ O / O _ O O O (filling the gap blocks the threat), and
    // the same shapes approached from the other side.
    if (oppPosCount === 0 && oppNegCount === 3 && hasOpp(x + dx, y + dy) && hasOpp(x + dx * 2, y + dy * 2)) {
      return true;
    }
    if (oppNegCount === 0 && oppPosCount === 3 && hasOpp(x - dx, y - dy) && hasOpp(x - dx * 2, y - dy * 2)) {
      return true;
    }
    // Block O O _ O O (P fills the middle gap)
    if (oppPosCount === 2 && oppNegCount === 2) return true;
    if (oppNegCount === 3 && isEmpty(x + dx, y + dy) && hasOpp(x + dx * 2, y + dy * 2)) return true;
    if (oppPosCount === 3 && isEmpty(x - dx, y - dy) && hasOpp(x - dx * 2, y - dy * 2)) return true;
  }
  return false;
}

// Would placing `player`'s stone at (x, y) capture a pair of opponent
// stones, or defend one of `player`'s own pairs against a capture, in any
// of the 8 directions? Ports PenteGame::evaluateMove's
// captureCount/blockCaptureCount patterns exactly (minus the vulnerable-
// move penalty and the Keryo 3-stone variant, neither asked for here).
function wouldCaptureOrDefend(x, y, player) {
  const opponent = player === 1 ? 2 : 1;
  for (const [dx, dy] of ALL_DIRS) {
    const x1 = x + dx, y1 = y + dy;
    const x2 = x + dx * 2, y2 = y + dy * 2;
    const x3 = x + dx * 3, y3 = y + dy * 3;
    if (!inBoard(x3, y3)) continue;
    // Capture: (place) - oppStone - oppStone - myStone (completes a capture)
    if (hasStone(x1, y1, opponent) && hasStone(x2, y2, opponent) && hasStone(x3, y3, player)) return true;
    // Defend: (place) - myStone - myStone - oppStone (fills the open end of
    // a pair the opponent could otherwise have flanked and captured)
    if (hasStone(x1, y1, player) && hasStone(x2, y2, player) && hasStone(x3, y3, opponent)) return true;
  }
  return false;
}

// Whether (x, y) is worth a glance for `player` under any of the three
// categories, either side - a plain OR, not a count: this only ever drives
// a single flat highlight (see tacticalHighlightShadow), so which or how
// many categories matched doesn't change the visual.
function isTacticalCell(x, y, player) {
  return (
    wouldCreateOpenThree(x, y, player) ||
    wouldBlockOpenThree(x, y, player) ||
    wouldCreateFourThreat(x, y, player) ||
    wouldBlockFourThreat(x, y, player) ||
    wouldCaptureOrDefend(x, y, player)
  );
}

// Same flat darkening the old prior-based highlight used (see git history)
// - now driven by real board patterns instead of a heuristic score, but
// still just the one shade, not a color per category.
const TACTICAL_HIGHLIGHT_DARKNESS = 0.35;

function tacticalHighlightShadow(x, y, player) {
  return isTacticalCell(x, y, player) ? `inset 0 0 0 999px rgba(0, 0, 0, ${TACTICAL_HIGHLIGHT_DARKNESS})` : '';
}

// --- Rendering ---
function render() {
  renderBoard();
  renderMovesTable();
  renderStatus();
  renderStarButton();
  renderDepthSearchAvailability();
}

// Depth Solve's own frontier-finding walk (find_deepest_promising_leaf) is
// built entirely around MCTS iteration counts/the NN evaluator - there's no
// PNS equivalent of "deepen the current best line" (see the backend's own
// 400 guard on both its endpoints) - so both buttons are disabled outright
// while a SOLVE_* level is selected, rather than left to fail on click.
function renderDepthSearchAvailability() {
  const disabled = isSolveLevel(currentLevel());
  depthSearchBtn.disabled = disabled;
  jumpToTargetBtn.disabled = disabled;
  depthSearchBtn.title = disabled
    ? "Depth Solve doesn't support PNS solve levels - pick a different Search level first"
    : depthSearchBtnDefaultTitle;
}

function renderBoard() {
  const cells = boardEl.children;
  const mover = game.getCurrentPlayer();
  for (let y = 0; y < BOARD_SIZE; y++) {
    for (let x = 0; x < BOARD_SIZE; x++) {
      const cell = cells[cellIndex(x, y)];
      cell.innerHTML = '';
      cell.classList.remove('last-move', 'hovered', 'hovered-exact');
      cell.style.boxShadow = '';
      cell.dataset.tooltip = moveStr(x, y); // plain coordinate by default - see the ghost loop below for DB Val
      const stoneVal = game.getStoneAt(x, y); // 0=empty, 1=engine BLACK, 2=engine WHITE
      cell.classList.toggle('occupied', stoneVal !== 0);
      if (stoneVal === 1 || stoneVal === 2) {
        const stone = document.createElement('div');
        stone.className = 'stone ' + displayColor(stoneVal).toLowerCase();
        cell.appendChild(stone);
      } else if (tacticalHintsEnabled()) {
        // Tactical pattern highlighting (see its own section above) - every
        // empty cell, not just ones the book has ever expanded onto. Gated
        // on the settings toggle rather than skipped upstream, since it's a
        // pure display preference - the underlying computation never
        // depends on anything this flag would need to short-circuit for.
        const shadow = tacticalHighlightShadow(x, y, mover);
        if (shadow) cell.style.boxShadow = shadow;
      }
    }
  }

  const last = moveHistory[moveHistory.length - 1];
  if (last) {
    const { x, y } = parseMoveStr(last);
    cells[cellIndex(x, y)].classList.add('last-move');
  }

  // Ghost overlay: every currently-allowed candidate reply the book knows
  // about for the side to move, numbered by rank - a removed move doesn't
  // linger here dimmed, since removeAllowedMove really deletes its data now
  // (see allowedTopMoves()), not just detaches it from view. Not-yet-queued
  // moves are faint; queued/in-progress/expanded ones are shown solid but
  // still lighter than a real stone.
  //
  // Each move is drawn at EVERY cell in its board-symmetry orbit (see
  // orbitOfMove), not just its one literal stored cell - book_db itself only
  // ever stores one representative per symmetry class (api/kv_store.py's
  // dedupe_symmetric_moves), so a position with a residual symmetry (the
  // forced center opening, "K10 L9", ...) would otherwise show a move's
  // ghost on only one of several cells that are actually the exact same
  // choice, leaving its other, equally-real cells looking like unexplored
  // empty squares. Same rank number and styling on every cell in the
  // orbit, but the tooltip names THAT cell's own label (not whichever
  // label the API happened to return) - see onCellClick for the matching
  // click-side half of this (any of those cells plays as itself - see
  // isKnownMove - rather than being redirected to whichever twin book_db
  // happens to store).
  if (bookEntry) {
    const toMoveColor = displayColor(mover).toLowerCase();
    const moves = allowedTopMoves();
    const stab = stabilizerOfBoard(currentStones());
    moves.forEach((m, i) => {
      const expanded = moveState(m) !== 'none';
      const childValue = childValueForViewer(m);
      orbitOfMove(m.move, stab).forEach(move => {
        const { x, y } = parseMoveStr(move);
        const cell = cells[cellIndex(x, y)];
        if (cell.classList.contains('occupied')) return; // shouldn't happen, but never draw a ghost over a real stone
        if (childValue != null) {
          cell.dataset.tooltip = `${move} - ${childValue.toFixed(3)}`;
        }
        const ghost = document.createElement('div');
        ghost.className = 'stone ghost ' + toMoveColor + (expanded ? ' expanded' : '');
        ghost.textContent = String(i + 1);
        cell.appendChild(ghost);
      });
    });
  }
}

// Every node's own value is stored from the perspective of whoever just
// moved to reach it (confirmed empirically: a hand-built forced-loss
// position shows the losing side's own replies as SOLVED_LOSS with a very
// negative avgValue - see renderMovesTable's own comment for the full
// story). For a candidate move m, that's the player actually choosing among
// these moves - so m.avgValue already needs no flip. m.childBestMoveValue is
// one ply further still (m's own child's best reply) - the "last mover"
// there is the opponent, so this needs exactly one flip to read the same way.
function childValueForViewer(m) {
  return m.childBestMoveValue == null ? null : -m.childBestMoveValue;
}

// Same status-then-value ranking api/kv_store.py's compute_book_best_move
// uses for bookBestMove/bookBestValue (see its own rank_key) - status has to
// come first here too, or a proven SOLVED_LOSS move can still sort to the
// top of the table on a fluky leftover value (e.g. a search that proved the
// loss almost immediately, before childBestMoveValue/avgValue had enough
// visits to mean anything - status_rank fully overrides that instead of
// tie-breaking against it), leaving the table's own #1 row disagreeing with
// what bookBestMove just backpropagated. A proven win beats everything;
// among the rest, not-a-proven-loss beats a proven loss; ties within a tier
// broken by DB Val (the deeper, more authoritative number) if both have
// one, falling back to MCTS (avgValue) when either doesn't. A move with
// no numeric read at all on the field being compared sorts after one that
// has it; Array.prototype.sort is stable, so two moves with nothing left to
// compare keep the engine's own strength order (see
// ParallelMCTS::getTopMoves) instead of getting shuffled arbitrarily.
function statusRank(m) {
  return m.status === 'SOLVED_WIN' ? 0 : m.status === 'SOLVED_LOSS' ? 2 : 1;
}

// Display-only shorthand for a solvedStatus - the SOLVED_ prefix never
// carries information a reader doesn't already have from context (the
// moves table and status bar are both clearly about solved-ness already).
const SHORT_STATUS = { SOLVED_WIN: 'WIN', SOLVED_LOSS: 'LOSS', SOLVED_DRAW: 'DRAW' };
function shortStatus(status) {
  return SHORT_STATUS[status] ?? status;
}

function compareByValue(a, b) {
  const statusDiff = statusRank(a) - statusRank(b);
  if (statusDiff !== 0) return statusDiff;

  const aChild = childValueForViewer(a);
  const bChild = childValueForViewer(b);
  if (aChild != null && bChild != null) return bChild - aChild;
  if (aChild != null) return -1;
  if (bChild != null) return 1;

  if (a.avgValue != null && b.avgValue != null) return b.avgValue - a.avgValue;
  if (a.avgValue != null) return -1;
  if (b.avgValue != null) return 1;
  return 0;
}

// The subset actually in the position's allowedMoves right now, best-ranked
// first (see compareByValue) - what the board's ghost overlay (see
// renderBoard) and moves table (see renderMovesTable) both show and number,
// and the base for building a new list to PUT (see
// addAllowedMove/removeAllowedMove). A move the engine ranked in its own
// topMoves but that got removed here doesn't linger anywhere once
// removeAllowedMove deletes its underlying data - see set_allowed_moves.
function allowedTopMoves() {
  return bookEntry ? bookEntry.topMoves.filter(m => m.isAllowed).sort(compareByValue) : [];
}

function allowedMoveList() {
  return allowedTopMoves().map(m => m.move);
}

function renderMovesTable() {
  movesBody.innerHTML = '';
  if (!bookEntry) return;
  // Only already-allowed moves - unlike the board's ghost overlay (see
  // renderBoard), which still shows every candidate the book knows about,
  // this table is specifically the allowed-move list: every row here is
  // already "in", so they render identically (no dimming) and only ever
  // offer removal, never adding - a not-yet-allowed move gets added by
  // clicking it on the board instead (see onCellClick).
  const stab = stabilizerOfBoard(currentStones());
  allowedTopMoves().forEach((m, i) => {
    const row = document.createElement('tr');
    row.innerHTML = `<td>${i + 1}</td><td></td><td></td><td></td><td></td><td></td><td></td><td></td>`;
    const [moveCell, priorCell, visitsCell, valueCell, childValCell, actionsCell, deleteCell] = [
      row.children[1],
      row.children[2],
      row.children[3],
      row.children[4],
      row.children[5],
      row.children[6],
      row.children[7],
    ];

    // Every cell in this move's board-symmetry orbit is the exact same
    // logical choice (see orbitOfMove) - list them all, comma-separated,
    // canonical one (book_db's own stored label, `m.move`) first - rather
    // than showing only the one literal label book_db happens to store and
    // leaving its equally-real twins looking unlisted. Each still plays as
    // itself if clicked (see onCellClick's own reasoning). Hovering
    // anywhere in the cell - the whole comma-separated list's hitbox, not
    // just exactly on a label - highlights every cell in the orbit red;
    // hovering one specific label on top of that also picks out that one
    // cell with a yellow fill, so it's clear which literal cell a click
    // there would actually play.
    const orbit = orbitOfMove(m.move, stab);
    highlightCellOnHover(moveCell, orbit);
    orbit.forEach((move, orbitIdx) => {
      if (orbitIdx > 0) moveCell.appendChild(document.createTextNode(', '));
      const moveLink = document.createElement('a');
      moveLink.href = '#';
      moveLink.className = 'move-link';
      moveLink.textContent = move;
      // Same as clicking this move's cell on the board (see onCellClick) -
      // every row here is already allowed, so this always plays it.
      moveLink.addEventListener('click', e => {
        e.preventDefault();
        playMove(move);
      });
      highlightCellOnHover(moveLink, move, 'hovered-exact');
      moveCell.appendChild(moveLink);
    });

    const state = moveState(m);
    const pending = state === 'queued' || state === 'in-progress';
    // Also covers an already-expanded move's own child being requeued for a
    // deeper re-run (see the Actions column's own "requeued…" label below) -
    // DB Val treats that the same as never having a value at all, rather
    // than keeping the stale one around.
    const awaitingChildResult = pending || deepeningMoves.has(queueKey(m.move)) || m.childInProgress;

    // Priors: the engine's own heuristic/NN policy weight for this move,
    // straight from its last search at the parent - rounded to the nearest
    // hundredth (coarser than the engine's own text dump, which uses 3
    // decimal places - see ParallelMCTS::toJSON's ostream
    // setprecision(3)), since this table's own column is for a glance, not
    // the raw value. Always a real number, never blank - 0.0 is the
    // schema's own default for a manually-added move the engine never
    // itself explored (see _to_book_entry), same as a legitimately-computed
    // near-zero prior, so there's no "never expanded" case to special-case
    // here the way Visits/MCTS below do.
    priorCell.textContent = m.prior.toFixed(2);

    // Visits: the root-level MCTS visit count this move itself received in
    // the *parent's* own last search - how much of that search's attention
    // went to this particular candidate, not anything about its child. A
    // proven result beats reporting that count, same precedence the old
    // Status column gave it (see git history) - it's the one case that'd
    // otherwise have nowhere left to show at all now that column's gone. 0
    // for a manually-added move the engine never itself explored (see
    // _to_book_entry) - left blank rather than "0", same spirit as MCTS's
    // "N/A" below.
    visitsCell.textContent =
      m.status !== 'UNSOLVED' ? shortStatus(m.status) : m.visits ? formatCount(m.visits) : '';
    visitsCell.classList.toggle('heuristic-result', !bookEntry.usedNN);

    // MCTS: avgValue is already stored from the perspective of the
    // player actually choosing among these moves - every node's own value is
    // recorded for whoever just moved to reach it, and that's this move's
    // own chooser (see childValueForViewer's comment for how this was
    // confirmed). No flip needed. Null only for a manually-added move with
    // no engine data yet (see _to_book_entry).
    //
    // Shown regardless of `pending`: this move's own avgValue is a property
    // of the *parent's* last search, not of whatever's happening to this
    // move's own child right now - queuing/deepening/re-running the child
    // doesn't touch it at all (only re-running the parent itself would), so
    // there's no reason to blank an already-known value just because the
    // child happens to be mid-search.
    valueCell.textContent = m.avgValue === null ? 'N/A' : m.avgValue.toFixed(3);
    valueCell.classList.toggle('heuristic-result', !bookEntry.usedNN);

    // DB Val: the avgValue of the best reply found by the child's own,
    // independent search - one ply further than MCTS, so (see
    // childValueForViewer) it needs exactly one flip MCTS itself doesn't.
    // "TBD" whenever a fresh result is awaited (awaitingChildResult, above)
    // - whether this is the child's first-ever evaluation or a deeper
    // re-run replacing an already-known value - rather than quietly keeping
    // a stale number around; blank only if nothing's ever run and nothing's
    // in flight either.
    const childValue = awaitingChildResult ? null : childValueForViewer(m);
    if (childValue != null) {
      childValCell.textContent = childValue.toFixed(3);
    } else if (awaitingChildResult) {
      childValCell.textContent = 'TBD';
    }

    // Actions: a Queue/Deepen/Re-run request (only ever one of the three -
    // see rerunLabel - nothing while a job's already in flight, or once
    // this move is solved, since a proven result doesn't need re-searching).
    // The remove control gets its own column (deleteCell, below) instead of
    // sharing this one.
    if (!pending && m.status === 'UNSOLVED') {
      if (state === 'expanded') {
        // No button at all once already requeued (see deepeningMoves) - or
        // once the worker's actually picked it up (childInProgress, the raw
        // signal `expanded` itself deliberately masks - see
        // expanded_state's docstring) - so it can't be double-clicked while
        // the new result is still in flight. DB Val's own "TBD" already
        // covers signaling that to the viewer, so this is silent rather
        // than adding its own label here too.
        if (!awaitingChildResult) {
          const label = rerunLabel(m.childTargetVisits, m.childUsedNN);
          if (label) {
            const btn = document.createElement('button');
            btn.className = 'queue-btn';
            btn.textContent = label;
            btn.addEventListener('click', () => onDeepenClick(m.move, btn, label));
            highlightCellOnHover(btn, m.move);
            actionsCell.appendChild(btn);
            actionsCell.appendChild(document.createTextNode(' '));
          }
        }
      } else {
        const label = isSolveLevel(currentLevel()) ? 'Solve' : 'Queue';
        const btn = document.createElement('button');
        btn.className = 'queue-btn';
        btn.textContent = label;
        btn.addEventListener('click', () => onQueueClick(m.move, btn, label));
        highlightCellOnHover(btn, m.move);
        actionsCell.appendChild(btn);
        actionsCell.appendChild(document.createTextNode(' '));
      }
    }

    // Always a remove control, in its own column - every row here is
    // already allowed (see allowedTopMoves()), so there's never an add
    // case to offer.
    const removeBtn = document.createElement('button');
    removeBtn.className = 'remove-btn';
    removeBtn.title = `Delete ${m.move} (and its subtree, unless reachable elsewhere)`;
    removeBtn.innerHTML = ICONS.trash;
    removeBtn.addEventListener('click', () => removeAllowedMove(m.move, removeBtn));
    deleteCell.appendChild(removeBtn);

    movesBody.appendChild(row);
  });
}

function renderStatus() {
  // getBlackCaptures/getWhiteCaptures are the engine's own (BLACK-moves-first)
  // color labels - see displayColor - so the label swap has to happen here too.
  capturesEl.textContent = `Captures — ${displayColor(1)}: ${game.getBlackCaptures()}, ${displayColor(2)}: ${game.getWhiteCaptures()}`;

  // Only worth reporting the book-level solved status once it's actually
  // settled - UNSOLVED is the default/common case, not news.
  const solvedSuffix = bookEntry && bookEntry.solvedStatus !== 'UNSOLVED' ? `, ${shortStatus(bookEntry.solvedStatus)}` : '';
  // Dropped the "'s turn" / "book job:" framing words below - just the
  // status itself - so this line is short enough to not wrap (or at least
  // wrap a lot less often) on a narrow phone screen; see #status's own
  // min-height comment in style.css for why that wrapping mattered. The
  // search level (VERY_FAST/FAST/.../MAX) isn't shown here - visits alone
  // is the number a reader actually wants at a glance.
  const jobLine = bookEntry
    ? ` — ${bookEntry.jobStatus} (${(bookEntry.totalVisits / 1e6).toFixed(1)}M${bookEntry.usedNN ? ' NN' : ''} visits${solvedSuffix})`
    : ' — loading…';

  if (game.isGameOver()) {
    const winner = game.getWinner(); // 0=none, 1=engine BLACK, 2=engine WHITE
    statusEl.textContent = (winner === 0 ? 'Draw' : `${displayColor(winner)} wins!`) + jobLine;
  } else {
    const player = displayColor(game.getCurrentPlayer());
    statusEl.textContent = player + jobLine;
  }

  // Offer to re-run the CURRENT position deeper (or, at the same level, a
  // plain re-run) - same idea as the table's per-row action (see
  // renderMovesTable), just for the root instead of one of its candidate
  // moves. Unlike a child move's `expanded`, the root's own jobStatus is
  // never masked by a lingering result, so IN_PROGRESS alone is enough to
  // suppress this - no childInProgress-style helper needed here.
  if (bookEntry && bookEntry.solvedStatus === 'UNSOLVED' && bookEntry.jobStatus !== 'IN_PROGRESS') {
    if (deepeningMoves.has(rootDeepenKey())) {
      statusEl.appendChild(document.createTextNode(' (requeued…)'));
    } else {
      const label = rerunLabel(bookEntry.targetVisits, bookEntry.usedNN);
      if (label) {
        const btn = document.createElement('button');
        btn.className = 'queue-btn';
        btn.textContent = label;
        btn.addEventListener('click', () => onDeepenRootClick(btn, label));
        statusEl.appendChild(document.createTextNode(' '));
        statusEl.appendChild(btn);
      }
    }
  }
}

// --- Move / history handlers ---
// Drills into `move` as an actual play - shared by clicking an allowed cell
// on the board (see onCellClick) and clicking a move's own link in the
// table (see renderMovesTable). Every table row is already an allowed move
// (see allowedTopMoves()), so this should always succeed there; the legality
// check is still real, not just defensive, for the board's own click path.
function playMove(move) {
  if (game.isGameOver()) return;
  const { x, y } = parseMoveStr(move);
  if (!game.makeMove(x, y)) return; // illegal move (turn/capture/placement rules enforced by the engine)
  moveHistory.push(move);
  redoStack = [];
  loadBookEntry();
}

// Whether `move` is already known - either literally in allowedMoves, or
// (see renderBoard's ghost loop) a board-symmetric twin of one under the
// CURRENT position's own stabilizer. Only answers "is this a known choice",
// not which literal label it's a twin of: book_db's lookup canonicalizes
// whatever real move it's handed, regardless of which member of a
// symmetry class that is (api/kv_store.py's module docstring) - there's no
// reason to play a DIFFERENT cell than the one actually clicked just
// because it happens to share a symmetry class with something already
// known. See onCellClick, which uses this only to decide play-vs-add.
function isKnownMove(move) {
  const stab = stabilizerOfBoard(currentStones());
  return allowedMoveList().some(known => orbitOfMove(known, stab).includes(move));
}

// Clicking an empty cell that's already known (directly or via symmetry -
// see isKnownMove) plays it, literally - see playMove. Clicking any other
// empty cell - a fresh move the book has never seen, or one that was
// removed (and so has no ghost at all - see renderBoard) - doesn't move
// the game along; it adds that move to the position's allowed-move list
// instead (PUT /pente/book/allowed-moves), which is the only way a
// genuinely new move reaches the table.
function onCellClick(x, y) {
  if (game.isGameOver()) return;
  if (game.getStoneAt(x, y) !== 0) return;

  const move = moveStr(x, y);
  if (isKnownMove(move)) {
    playMove(move); // the cell actually clicked, not whichever twin book_db happens to store
  } else {
    addAllowedMove(move);
  }
}

// Clears any queuedMoves/deepeningMoves flag left over for this exact
// (position, move) pair - see addAllowedMove/removeAllowedMove. Without
// this, a move that was queued and then removed (or whose search failed)
// before ever actually expanding leaves a stale flag behind forever -
// loadBookEntry's own pruning only ever clears one once the move shows up
// expanded/in-progress, which a removed or failed move never will. Adding
// (or re-adding) that same move later would then show it as already
// "Queued"/"requeued…" even though nothing was actually queued this time.
function clearQueueFlags(move) {
  const key = queueKey(move);
  const hadQueued = queuedMoves.delete(key);
  const hadDeepening = deepeningMoves.delete(key);
  if (hadQueued) saveQueuedMoves();
  if (hadDeepening) saveDeepeningMoves();
}

async function addAllowedMove(move) {
  if (!bookEntry || allowedMovesBusy) return;
  clearQueueFlags(move);
  const allowed = allowedMoveList();
  if (!allowed.includes(move)) allowed.push(move);
  await applyAllowedMoves(allowed, `Adding ${move} to allowed moves…`, `Error adding ${move} to allowed moves`);
}

async function removeAllowedMove(move, btn) {
  if (!bookEntry || allowedMovesBusy) return;
  // Not just a visibility toggle - api/tasks/book.py's set_allowed_moves
  // deletes the move's own subtree outright (its result, its own allowed
  // moves, everything under it) if this position was its only parent -
  // real, possibly expensive computation, not recoverable short of
  // re-running the search. It's only ever *detached* (not deleted) if some
  // other position also has it in its own allowed moves.
  if (!confirm(`Delete ${move} and everything under it (unless it's also reachable from elsewhere)?`)) return;
  btn.disabled = true;
  clearQueueFlags(move);
  const allowed = allowedMoveList().filter(m => m !== move);
  await applyAllowedMoves(allowed, `Removing ${move} from allowed moves…`, `Error removing ${move} from allowed moves`, btn);
}

// `btn` (removeAllowedMove only) gets re-enabled on failure - on success the
// row it belongs to no longer exists after loadBookEntry() re-renders the table.
async function applyAllowedMoves(allowed, pendingMessage, errorPrefix, btn) {
  allowedMovesBusy = true;
  statusEl.textContent = pendingMessage;
  try {
    await putAllowedMoves(moveHistory, allowed);
    await loadBookEntry();
  } catch (e) {
    statusEl.textContent = `${errorPrefix}: ${e.message}`;
    if (btn) btn.disabled = false;
  } finally {
    allowedMovesBusy = false;
  }
}

function undoMove() {
  if (moveHistory.length <= 1) return; // can't undo the forced center opening
  redoStack.push(moveHistory.pop());
  replayHistory();
  loadBookEntry();
}

function redoMove() {
  if (redoStack.length === 0) return;
  const m = redoStack.pop();
  const { x, y } = parseMoveStr(m);
  game.makeMove(x, y);
  moveHistory.push(m);
  loadBookEntry();
}

// Fetches the book entry for the current position, then polls it while a
// search job is running so the table/board pick up progress and eventual
// results without a manual refresh.
async function loadBookEntry() {
  stopPolling();
  pruneExpiredQueueFlags(); // self-heals a stuck flag mid-session too, not just on reload
  syncUrl(); // every moveHistory change (play/undo/redo/reset) funnels through here
  bookEntry = null;
  render();

  const token = ++requestToken;
  try {
    const entry = await fetchBookEntry(moveHistory);
    if (token !== requestToken) return; // superseded by a newer request
    bookEntry = entry;

    // Once a move's own entry confirms it's actually expanded, the locally-queued
    // flag has served its purpose (bridging POST -> the worker picking it up) -
    // drop it so localStorage doesn't grow forever. That alone isn't enough,
    // though: a job that finishes WITHOUT ever producing a result (an
    // inconclusive PNS solve - see is_solve_level - is the common case, not
    // a rare failure) never becomes "expanded" at all, so a plain Queue/
    // Solve click on a never-before-touched move would otherwise sit
    // "queued" (and so stuck showing DB Val's "TBD" - see
    // renderMovesTable's awaitingChildResult) until the 5-minute TTL in
    // pruneExpiredQueueFlags eventually self-heals it. Tracking
    // everInProgressMoves (this move was actually seen running at some
    // point) lets this prune the instant it's seen to have stopped again,
    // regardless of whether that run found anything.
    let pruned = false;
    for (const m of allowedTopMoves()) {
      const key = queueKey(m.move);
      if (m.childInProgress) everInProgressMoves.add(key);
      const finishedWithoutExpanding = everInProgressMoves.has(key) && !m.childInProgress;
      if (queuedMoves.has(key) && (moveState(m) === 'expanded' || finishedWithoutExpanding)) {
        queuedMoves.delete(key);
        everInProgressMoves.delete(key);
        pruned = true;
      }
    }
    if (pruned) saveQueuedMoves();

    // Same idea for deepeningMoves: once the worker's actually picked up
    // the request, the local flag has served its purpose (bridging POST ->
    // pickup) and childInProgress/jobStatus - real, unmasked signals - take
    // over from here. Unlike queuedMoves above, this can't wait for
    // "expanded" (a re-run's target position was already expanded before
    // the click), and for a same-level re-run childTargetVisits never even
    // changes, so childInProgress is the only reliable signal.
    let deepenPruned = false;
    for (const m of allowedTopMoves()) {
      const key = queueKey(m.move);
      if (deepeningMoves.has(key) && m.childInProgress) {
        deepeningMoves.delete(key);
        deepenPruned = true;
      }
    }
    // The root's own jobStatus is never masked this way (see renderStatus),
    // so it's the same signal used to suppress the button in the first place.
    if (deepeningMoves.has(rootDeepenKey()) && bookEntry.jobStatus === 'IN_PROGRESS') {
      deepeningMoves.delete(rootDeepenKey());
      deepenPruned = true;
    }
    if (deepenPruned) saveDeepeningMoves();
  } catch (e) {
    if (token !== requestToken) return;
    statusEl.textContent = `Error loading book entry: ${e.message}`;
    return;
  }
  render();

  const childPending = allowedTopMoves().some(
    m =>
      moveState(m) === 'queued' ||
      moveState(m) === 'in-progress' ||
      deepeningMoves.has(queueKey(m.move)) ||
      m.childInProgress
  );
  const rootDeepening = deepeningMoves.has(rootDeepenKey());
  if (bookEntry.jobStatus === 'QUEUED' || bookEntry.jobStatus === 'IN_PROGRESS' || childPending || rootDeepening) {
    startPolling();
  }
}

function startPolling() {
  stopPolling();
  pollTimer = setTimeout(loadBookEntry, POLL_INTERVAL_MS);
}

function stopPolling() {
  if (pollTimer) clearTimeout(pollTimer);
  pollTimer = null;
}

async function onQueueClick(move, btn, label = 'Queue') {
  btn.disabled = true;
  btn.textContent = label === 'Solve' ? 'Solving…' : 'Queuing…';
  try {
    await queueEvaluation([...moveHistory, move]);
    queuedMoves.set(queueKey(move), Date.now());
    saveQueuedMoves();
    render();
    startPolling(); // pick up the job's real jobStatus once the worker gets to it
  } catch (e) {
    btn.disabled = false;
    btn.textContent = label;
    statusEl.textContent = `Error queuing move: ${e.message}`;
  }
}

// Shared by onDeepenClick (a table row) and onDeepenRootClick (the current
// position) - re-running an already-evaluated position at the currently
// selected level, deeper or the same (see rerunLabel), or running a PNS
// solve attempt at it ('Solve' - see isSolveLevel). `key` is
// deepeningMoves' bookkeeping key - queueKey(move) for a row, rootDeepenKey()
// for the root. `label` ('Deepen', 'Re-run', or 'Solve') is just what the
// button should say, both while waiting and if it needs to be restored on
// failure.
async function requeueEvaluation(moves, key, btn, label) {
  btn.disabled = true;
  btn.textContent = label === 'Re-run' ? 'Re-running…' : label === 'Solve' ? 'Solving…' : 'Requeuing…';
  try {
    await queueEvaluation(moves);
    deepeningMoves.set(key, Date.now());
    saveDeepeningMoves();
    render();
    startPolling();
  } catch (e) {
    btn.disabled = false;
    btn.textContent = label;
    statusEl.textContent = `Error requeuing: ${e.message}`;
  }
}

function onDeepenClick(move, btn, label) {
  return requeueEvaluation([...moveHistory, move], queueKey(move), btn, label);
}

function onDeepenRootClick(btn, label) {
  return requeueEvaluation(moveHistory, rootDeepenKey(), btn, label);
}

// Depth Solve (the button's own label - still DEPTH_SEARCH/depth-search
// underneath, see api/tasks/book.py's depth_search): queues a job that
// finds its own target rather than searching the current position itself
// (see queueDepthSearch) - so, unlike Queue/Deepen/Re-run, there's no
// specific move's state to track locally afterward. The button is only
// disabled for the moment it takes to confirm the POST landed, not for as
// long as the search itself runs - clicking it again right away is the
// whole point (see the toolbar button's title).
async function onDepthSearchClick() {
  depthSearchBtn.disabled = true;
  try {
    await queueDepthSearch(moveHistory, currentLevel());
    loadQueue(); // show it in the queue panel immediately rather than waiting for the next poll
  } catch (e) {
    statusEl.textContent = `Error queuing depth solve: ${e.message}`;
  } finally {
    depthSearchBtn.disabled = false;
  }
}

// Jumps the board straight to wherever a Depth Solve from here would land,
// without actually queuing one - just the read-only GET above, then
// newGame() to replay onto that exact position, same as loading a shared
// link (see loadMovesFromUrl).
async function onJumpToDepthSearchTargetClick() {
  jumpToTargetBtn.disabled = true;
  try {
    const { moves } = await fetchDepthSearchTarget(moveHistory, currentLevel());
    newGame(moves); // replays onto that position and syncs the URL, same as loadMovesFromUrl's own newGame() call
  } catch (e) {
    statusEl.textContent = `Error finding Depth Solve target: ${e.message}`;
  } finally {
    jumpToTargetBtn.disabled = false;
  }
}

// Reset always starts fresh at the center opening, ignoring the URL (unlike
// the initial load below) - and () => newGame(), not newGame directly, since
// addEventListener would otherwise pass the click event itself as
// initialMoves.
resetBtn.addEventListener('click', () => newGame());
undoBtn.addEventListener('click', undoMove);
redoBtn.addEventListener('click', redoMove);

// Left/right arrow keys mirror the undo/redo buttons - skipped while a form
// control has focus (e.g. the settings dialog's level <select>) so arrow
// keys still do their normal job there instead of also moving the board.
document.addEventListener('keydown', (e) => {
  if (['INPUT', 'SELECT', 'TEXTAREA'].includes(document.activeElement?.tagName)) return;
  if (e.key === 'ArrowLeft') undoMove();
  else if (e.key === 'ArrowRight') redoMove();
});
refreshBtn.addEventListener('click', loadBookEntry);
starBtn.addEventListener('click', toggleStarred);
depthSearchBtn.addEventListener('click', onDepthSearchClick);
jumpToTargetBtn.addEventListener('click', onJumpToDepthSearchTargetClick);

PenteModule().then(mod => {
  Module = mod;
  newGame(loadMovesFromUrl());
});

// Independent of the game/board above (see loadQueue's own comment) - starts
// right away rather than waiting on PenteModule, and keeps polling for the
// life of the page.
loadQueue();
setInterval(loadQueue, POLL_INTERVAL_MS);

// Independent of everything above too - purely local state, nothing to
// fetch, so it doesn't need to wait on PenteModule or any poll cycle either.
renderSavedGames();
