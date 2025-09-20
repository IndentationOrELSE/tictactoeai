// Game state
let board = Array(9).fill(0);
let gameOver = false;
let humanFirst = true;
let currentPlayer = 1;
let showPredictions = false;

// Statistics
let stats = { humanWins: 0, aiWins: 0, draws: 0 };

// Neural Network (Real AI!)
let neuralNetwork;
let gameMemory = [];
let isTraining = false;

// Initialize TensorFlow model
async function createNeuralNetwork() {
	neuralNetwork = tf.sequential({
		layers: [
			tf.layers.dense({
				inputShape: [9],
				units: 64,
				activation: 'relu',
				name: 'hidden1'
			}),
			tf.layers.dense({
				units: 32,
				activation: 'relu',
				name: 'hidden2'
			}),
			tf.layers.dense({
				units: 9,
				activation: 'linear',  // Output move values
				name: 'output'
			})
		]
	});
	
	neuralNetwork.compile({
		optimizer: tf.train.adam(0.01),
		loss: 'meanSquaredError'
	});
	
	console.log("🧠 Neural Network Created!");
	console.log("Layers:", neuralNetwork.layers.length);
	console.log("Total parameters:", neuralNetwork.countParams());
}

async function predictMove(boardState) {
	if (!neuralNetwork) return Array(9).fill(0);
	
	const prediction = await neuralNetwork.predict(
		tf.tensor2d([boardState], [1, 9])
	);
	
	const values = await prediction.data();
	prediction.dispose();
	
	return Array.from(values);
}

async function trainNetworkOnGame(gameData) {
	if (!neuralNetwork || gameData.length < 2) return;
	
	const inputs = [];
	const targets = [];
	
	for (let i = 0; i < gameData.length - 1; i++) {
		const { board: currentBoard, move, player } = gameData[i];
		const nextState = gameData[i + 1];
		
		if (player === -1) { // AI move
			inputs.push([...currentBoard]);
			
			// Create target: current predictions + reward for actual move
			const currentPredictions = await predictMove(currentBoard);
			
			// Calculate reward based on game outcome
			let reward = 0;
			if (gameData[gameData.length - 1].winner === -1) reward = 1; // AI won
			else if (gameData[gameData.length - 1].winner === 1) reward = -1; // AI lost
			else reward = 0; // Draw
			
			// Update the prediction for the move that was actually made
			currentPredictions[move] += reward * 0.1;
			targets.push(currentPredictions);
		}
	}
	
	if (inputs.length > 0) {
		const inputTensor = tf.tensor2d(inputs);
		const targetTensor = tf.tensor2d(targets);
		
		await neuralNetwork.fit(inputTensor, targetTensor, {
			epochs: 1,
			verbose: 0
		});
		
		inputTensor.dispose();
		targetTensor.dispose();
	}
}

function initializeGame() {
	createBoard();
	updateStats();
	createNeuralNetwork().then(() => {
		newGame();
	});
}

function createBoard() {
	const boardElement = document.getElementById('gameBoard');
	boardElement.innerHTML = '';
	
	for (let i = 0; i < 9; i++) {
		const cell = document.createElement('div');
		cell.className = 'cell';
		cell.dataset.index = i;
		cell.onclick = () => makeHumanMove(i);
		boardElement.appendChild(cell);
	}
}

function newGame() {
	board = Array(9).fill(0);
	gameOver = false;
	currentPlayer = humanFirst ? 1 : -1;
	gameMemory = [];
	
	updateBoard();
	updateNeuronVisualization();
	
	if (currentPlayer === -1) {
		document.getElementById('gameStatus').innerHTML = '<span class="ai-thinking">🧠 AI neural network is thinking...</span>';
		setTimeout(() => makeAIMove(), 1500);
	} else {
		document.getElementById('gameStatus').textContent = "Your turn! Click a square to make your move.";
	}
	
	updatePredictions();
}

async function makeHumanMove(position) {
	if (gameOver || board[position] !== 0 || currentPlayer !== 1) return;
	
	// Record the move
	gameMemory.push({
		board: [...board],
		move: position,
		player: 1
	});
	
	board[position] = 1;
	currentPlayer = -1;
	updateBoard();
	updateNeuronVisualization();
	
	const winner = checkWinner();
	if (winner !== null) {
		endGame(winner);
		return;
	}
	
	document.getElementById('gameStatus').innerHTML = '<span class="ai-thinking">🧠 AI neural network is thinking...</span>';
	setTimeout(() => makeAIMove(), 1500);
}

async function makeAIMove() {
	if (gameOver || !neuralNetwork) return;
	
	// Get neural network predictions
	const predictions = await predictMove(board);
	
	// Find valid moves
	const validMoves = board.map((cell, index) => cell === 0 ? index : null)
							.filter(x => x !== null);
	
	if (validMoves.length === 0) return;
	
	// Choose move with highest prediction (among valid moves)
	let bestMove = validMoves[0];
	let bestScore = predictions[bestMove];
	
	for (const move of validMoves) {
		if (predictions[move] > bestScore) {
			bestScore = predictions[move];
			bestMove = move;
		}
	}
	
	// Record the move
	gameMemory.push({
		board: [...board],
		move: bestMove,
		player: -1
	});
	
	board[bestMove] = -1;
	currentPlayer = 1;
	updateBoard();
	updateNeuronVisualization();
	
	const winner = checkWinner();
	if (winner !== null) {
		endGame(winner);
		return;
	}
	
	document.getElementById('gameStatus').textContent = "Your turn! Click a square to make your move.";
	updatePredictions();
}

function checkWinner() {
	const lines = [
		[0, 1, 2], [3, 4, 5], [6, 7, 8], // rows
		[0, 3, 6], [1, 4, 7], [2, 5, 8], // columns
		[0, 4, 8], [2, 4, 6] // diagonals
	];
	
	for (const line of lines) {
		const values = line.map(pos => board[pos]);
		const sum = values.reduce((a, b) => a + b, 0);
		
		if (Math.abs(sum) === 3) {
			line.forEach(pos => {
				document.querySelector(`[data-index="${pos}"]`).classList.add('winning');
			});
			return sum > 0 ? 1 : -1;
		}
	}
	
	return board.includes(0) ? null : 0;
}

async function endGame(winner) {
	gameOver = true;
	
	// Record final game state
	gameMemory.push({
		board: [...board],
		winner: winner,
		gameOver: true
	});
	
	if (winner === 1) {
		stats.humanWins++;
		document.getElementById('gameStatus').textContent = "🎉 You won! The AI's neural network will learn from this defeat.";
	} else if (winner === -1) {
		stats.aiWins++;
		document.getElementById('gameStatus').textContent = "🤖 AI wins! Its neural network is getting smarter.";
	} else {
		stats.draws++;
		document.getElementById('gameStatus').textContent = "🤝 It's a draw! The neural network learns from ties too.";
	}
	
	// Train the neural network on this game
	if (!isTraining) {
		setTimeout(async () => {
			await trainNetworkOnGame(gameMemory);
			console.log("🧠 Neural network updated from game experience!");
		}, 1000);
	}
	
	updateStats();
}

async function trainAI() {
	if (isTraining) return;
	
	isTraining = true;
	const trainBtn = document.getElementById('trainBtn');
	trainBtn.disabled = true;
	trainBtn.textContent = '🧠 Training...';
	
	const progressDiv = document.getElementById('trainingProgress');
	const progressFill = document.getElementById('progressFill');
	const progressPercent = document.getElementById('trainingPercent');
	
	progressDiv.style.display = 'block';
	
	document.getElementById('gameStatus').innerHTML = '<span class="ai-thinking">🧠 Neural network training in progress...</span>';
	
	const trainingGames = 100;
	
	for (let game = 0; game < trainingGames; game++) {
		const gameData = await simulateTrainingGame();
		await trainNetworkOnGame(gameData);
		
		const progress = ((game + 1) / trainingGames) * 100;
		progressFill.style.width = progress + '%';
		progressPercent.textContent = Math.round(progress) + '%';
		
		// Allow UI to update
		if (game % 10 === 0) {
			await new Promise(resolve => setTimeout(resolve, 50));
		}
	}
	
	progressDiv.style.display = 'none';
	isTraining = false;
	trainBtn.disabled = false;
	trainBtn.textContent = '🧠 Train AI (100 games)';
	
	document.getElementById('gameStatus').textContent = "🎓 Neural network training complete! The AI should be significantly smarter now.";
	
	setTimeout(() => {
		if (!gameOver) {
			document.getElementById('gameStatus').textContent = "Your turn! Click a square to make your move.";
		}
	}, 3000);
}

async function simulateTrainingGame() {
	let gameBoard = Array(9).fill(0);
	let gamePlayer = Math.random() > 0.5 ? 1 : -1;
	let gameData = [];
	
	while (true) {
		const validMoves = gameBoard.map((cell, index) => cell === 0 ? index : null)
									.filter(x => x !== null);
		if (validMoves.length === 0) break;
		
		let move;
		if (gamePlayer === -1 && neuralNetwork) {
			// AI uses neural network
			const predictions = await predictMove(gameBoard);
			move = validMoves[0];
			let bestScore = predictions[move];
			
			for (const validMove of validMoves) {
				if (predictions[validMove] > bestScore) {
					bestScore = predictions[validMove];
					move = validMove;
				}
			}
		} else {
			// Random move for opponent
			move = validMoves[Math.floor(Math.random() * validMoves.length)];
		}
		
		gameData.push({
			board: [...gameBoard],
			move: move,
			player: gamePlayer
		});
		
		gameBoard[move] = gamePlayer;
		
		const winner = checkWinnerForBoard(gameBoard);
		if (winner !== null) {
			gameData.push({
				board: [...gameBoard],
				winner: winner,
				gameOver: true
			});
			break;
		}
		
		gamePlayer *= -1;
	}
	
	return gameData;
}

function checkWinnerForBoard(gameBoard) {
	const lines = [
		[0, 1, 2], [3, 4, 5], [6, 7, 8], // rows
		[0, 3, 6], [1, 4, 7], [2, 5, 8], // columns
		[0, 4, 8], [2, 4, 6] // diagonals
	];
	
	for (const line of lines) {
		const values = line.map(pos => gameBoard[pos]);
		const sum = values.reduce((a, b) => a + b, 0);
		
		if (Math.abs(sum) === 3) {
			return sum > 0 ? 1 : -1;
		}
	}
	
	return gameBoard.includes(0) ? null : 0;
}

function toggleFirstPlayer() {
	humanFirst = !humanFirst;
	document.getElementById('firstPlayer').textContent = humanFirst ? 'Human' : 'AI';
}

function updateBoard() {
	const cells = document.querySelectorAll('.cell');
	cells.forEach((cell, index) => {
		cell.classList.remove('winning', 'occupied', 'x-mark', 'o-mark', 'predicted');
		
		if (board[index] === 1) {
			cell.textContent = '✕';
			cell.classList.add('occupied', 'x-mark');
		} else if (board[index] === -1) {
			cell.textContent = '◯';
			cell.classList.add('occupied', 'o-mark');
		} else {
			cell.textContent = '';
		}
	});
}

async function updatePredictions() {
	if (!showPredictions || !neuralNetwork || gameOver) {
		document.getElementById('predictionGrid').innerHTML = '';
		return;
	}
	
	const predictions = await predictMove(board);
	const predictionGrid = document.getElementById('predictionGrid');
	
	let html = '';
	let bestScore = Math.max(...predictions.filter((_, i) => board[i] === 0));
	
	for (let i = 0; i < 9; i++) {
		let className = 'prediction-cell';
		let content = '';
		
		if (board[i] === 0) {
			const score = predictions[i].toFixed(2);
			content = score;
			if (predictions[i] === bestScore) {
				className += ' best';
				// Highlight best move on board
				document.querySelector(`[data-index="${i}"]`).classList.add('predicted');
			}
		} else {
			content = board[i] === 1 ? '✕' : '◯';
		}
		
		html += `<div class="${className}">${content}</div>`;
	}
	
	predictionGrid.innerHTML = html;
	document.getElementById('predictionToggle').textContent = 'Hide AI Thinking';
}

function updateNeuronVisualization() {
	// Animate input neurons based on board state
	for (let i = 0; i < 9; i++) {
		const neuron = document.getElementById(`input${i}`);
		neuron.classList.remove('active');
		
		if (board[i] !== 0) {
			setTimeout(() => {
				neuron.classList.add('active');
			}, i * 100);
		}
	}
	
	// Animate hidden layer neurons randomly (simulating thinking)
	if (!gameOver && currentPlayer === -1) {
		for (let i = 0; i < 6; i++) {
			setTimeout(() => {
				const neuron = document.getElementById(`hidden${i}`);
				neuron.classList.add('active');
				setTimeout(() => neuron.classList.remove('active'), 800);
			}, Math.random() * 1000);
		}
	}
	// Animate output neurons based on AI predictions
if (!gameOver && neuralNetwork) {
    predictMove(board).then(predictions => {
        const maxPrediction = Math.max(...predictions);
        const minPrediction = Math.min(...predictions);
        const range = maxPrediction - minPrediction;
        
        for (let i = 0; i < 9; i++) {
            const neuron = document.getElementById(`output${i}`);
            neuron.classList.remove('active');
            
            // Light up neurons based on prediction strength
            if (range > 0) {
                const strength = (predictions[i] - minPrediction) / range;
                if (strength > 0.3) { // Threshold for activation
                    setTimeout(() => {
                        neuron.classList.add('active');
                    }, i * 50);
                }
            }
        }
    });
}
}

function updateStats() {
	document.getElementById('humanWins').textContent = stats.humanWins;
	document.getElementById('aiWins').textContent = stats.aiWins;
	document.getElementById('draws').textContent = stats.draws;
}

// Initialize the game when page loads
window.onload = initializeGame;