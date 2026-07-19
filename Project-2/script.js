const cells = document.querySelectorAll(".cell");
const statusText = document.getElementById("status");
const restartBtn = document.getElementById("restart");

let board = ["", "", "", "", "", "", "", "", ""];
const HUMAN = "X";
const AI = "O";
let gameActive = true;

const winningCombinations = [
    [0, 1, 2],
    [3, 4, 5],
    [6, 7, 8],
    [0, 3, 6],
    [1, 4, 7],
    [2, 5, 8],
    [0, 4, 8],
    [2, 4, 6]
];

// Add click listeners
cells.forEach((cell, index) => {
    cell.addEventListener("click", () => humanMove(index));
});

// Restart Button
restartBtn.addEventListener("click", restartGame);

// Human Move
function humanMove(index) {

    if (!gameActive || board[index] !== "") return;

    board[index] = HUMAN;
    cells[index].textContent = HUMAN;

    if (checkWinner(board, HUMAN)) {
        statusText.textContent = "You Win!";
        gameActive = false;
        return;
    }

    if (isDraw(board)) {
        statusText.textContent = "Match Draw!";
        gameActive = false;
        return;
    }

    statusText.textContent = "AI Thinking...";

    setTimeout(() => {
        aiMove();
    }, 300);
}

// AI Move
function aiMove() {

    let bestMove = minimax(board, AI).index;

    board[bestMove] = AI;
    cells[bestMove].textContent = AI;

    if (checkWinner(board, AI)) {
        statusText.textContent = "AI Wins!";
        gameActive = false;
        return;
    }

    if (isDraw(board)) {
        statusText.textContent = "Match Draw!";
        gameActive = false;
        return;
    }

    statusText.textContent = "Your Turn";
}

// Minimax Algorithm
function minimax(newBoard, player) {

    let availableSpots = emptySquares(newBoard);

    if (checkWinner(newBoard, HUMAN)) {
        return { score: -10 };
    }

    if (checkWinner(newBoard, AI)) {
        return { score: 10 };
    }

    if (availableSpots.length === 0) {
        return { score: 0 };
    }

    let moves = [];

    for (let i = 0; i < availableSpots.length; i++) {

        let move = {};
        move.index = availableSpots[i];

        newBoard[availableSpots[i]] = player;

        if (player === AI) {
            let result = minimax(newBoard, HUMAN);
            move.score = result.score;
        } else {
            let result = minimax(newBoard, AI);
            move.score = result.score;
        }

        newBoard[availableSpots[i]] = "";

        moves.push(move);
    }

    let bestMove;

    if (player === AI) {

        let bestScore = -Infinity;

        for (let i = 0; i < moves.length; i++) {

            if (moves[i].score > bestScore) {
                bestScore = moves[i].score;
                bestMove = i;
            }

        }

    } else {

        let bestScore = Infinity;

        for (let i = 0; i < moves.length; i++) {

            if (moves[i].score < bestScore) {
                bestScore = moves[i].score;
                bestMove = i;
            }

        }

    }

    return moves[bestMove];
}

// Empty Cells
function emptySquares(boardState) {

    let empty = [];

    for (let i = 0; i < boardState.length; i++) {

        if (boardState[i] === "") {
            empty.push(i);
        }

    }

    return empty;
}

// Winner Check
function checkWinner(boardState, player) {

    for (let combo of winningCombinations) {

        let [a, b, c] = combo;

        if (
            boardState[a] === player &&
            boardState[b] === player &&
            boardState[c] === player
        ) {
            return true;
        }

    }

    return false;
}

// Draw Check
function isDraw(boardState) {

    return emptySquares(boardState).length === 0;

}

// Restart
function restartGame() {

    board = ["", "", "", "", "", "", "", "", ""];
    gameActive = true;

    statusText.textContent = "Your Turn";

    cells.forEach(cell => {
        cell.textContent = "";
    });

}