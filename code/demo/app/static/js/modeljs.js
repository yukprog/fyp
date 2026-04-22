let canvas, ctx, shiftedCanvas, shiftedCtx;
let isDrawing = false;
let lastX = 0, lastY = 0;

const REJECTION_THRESHOLD = 0.2;

/**
 * Initializes the main and shifted canvases and their drawing contexts.
 */
function initializeCanvas() {
    canvas = document.getElementById('drawing-board');
    ctx = canvas.getContext('2d');
    shiftedCanvas = document.getElementById('shifted-canvas');
    shiftedCtx = shiftedCanvas.getContext('2d');
    clearCanvas();
}

/**
 * Clears both canvases and resets the UI to its initial state.
 */
function clearCanvas() {
    ctx.fillStyle = 'white';
    ctx.fillRect(0, 0, canvas.width, canvas.height);
    shiftedCtx.fillStyle = 'white';
    shiftedCtx.fillRect(0, 0, shiftedCanvas.width, shiftedCanvas.height);

    document.getElementById('centered-preview').classList.remove('hidden');
    document.getElementById('results-panel').classList.add('hidden');

    document.getElementById('confidence-list').innerHTML = '';
    document.getElementById('progress-container').style.display = 'none';
    document.getElementById('progress-container-results').style.display = 'none';
}

/**
 * Gets the mouse or touch position relative to the canvas.
 * @param {Event} e - The mouse or touch event.
 * @param {HTMLCanvasElement} targetCanvas - The canvas element to get coordinates relative to.
 * @returns {Array<number>} An array containing the [x, y] coordinates.
 */
function getMousePos(e, targetCanvas) {
    const rect = targetCanvas.getBoundingClientRect();
    if (e.touches && e.touches.length > 0) {
        return [e.touches[0].clientX - rect.left, e.touches[0].clientY - rect.top];
    }
    return [e.clientX - rect.left, e.clientY - rect.top];
}

/**
 * Starts the drawing process on the canvas.
 * @param {Event} e - The mouse or touch event.
 */
function startDrawing(e) { isDrawing = true; [lastX, lastY] = getMousePos(e, canvas); }

/**
 * Draws a line on the canvas based on mouse or touch movement.
 * @param {Event} e - The mouse or touch event.
 */
function draw(e) {
    if (!isDrawing) return;
    e.preventDefault();
    ctx.lineWidth = 10;
    ctx.lineCap = 'round';
    ctx.strokeStyle = 'black';
    const [x, y] = getMousePos(e, canvas);
    ctx.beginPath();
    ctx.moveTo(lastX, lastY);
    ctx.lineTo(x, y);
    ctx.stroke();
    [lastX, lastY] = [x, y];
}

/**
 * Stops the drawing process.
 */
function stopDrawing() { isDrawing = false; }

/**
 * Handles the prediction process by sending the canvas image to the server
 * and processing the streamed response.
 */
async function handlePrediction() {
    const imageData = canvas.toDataURL('image/png');
    const centered = document.getElementById('centered-preview');
    const resultsPanel = document.getElementById('results-panel');

    centered.classList.add('hidden');
    resultsPanel.classList.remove('hidden');

    shiftedCtx.drawImage(canvas, 0, 0);

    const progressContainer = document.getElementById('progress-container-results');
    const progressBar = document.getElementById('progress-bar-results');
    const progressText = document.getElementById('progress-text-results');

    progressContainer.style.display = 'block';
    progressBar.style.width = '0%';
    progressText.textContent = 'Predicting...';

    try {
        const response = await fetch('/predict', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ imageData })
        });

        if (!response.ok) throw new Error('Server error');

        const reader = response.body.getReader();
        const decoder = new TextDecoder();
        let buffer = '';

        while (true) {
            const { value, done } = await reader.read();
            if (done) break;
            buffer += decoder.decode(value, { stream: true });
            const events = buffer.split('\n\n');
            buffer = events.pop();

            for (const event of events) {
                if (event.startsWith('data:')) {
                    const dataStr = event.substring(5).trim();
                    try {
                        const data = JSON.parse(dataStr);
                        if (data.type === 'result') {
                            displayResults(data.predictions);
                            progressText.textContent = 'Complete!';
                            progressBar.style.width = '100%';
                        } else if (data.type === 'error') {
                            displayError(data.message);
                            progressContainer.style.display = 'none';
                        } else if (data.type === 'progress') {
                            progressBar.style.width = `${data.value}%`;
                        } else if (data.type === 'status') {
                            progressText.textContent = data.message;
                        }
                    } catch (e) {}
                }
            }
        }
    } catch (error) {
        console.error(error);
        displayError('Could not connect to the server.');
        progressContainer.style.display = 'none';
    }
}

/**
 * Displays the prediction results in the UI.
 * @param {Array<object>} predictions - An array of prediction objects from the server.
 */
function displayResults(predictions) {
    const container = document.getElementById('confidence-list');
    container.innerHTML = '';
    console.log(predictions);
    if (!predictions || predictions.length === 0 || predictions[0].score < REJECTION_THRESHOLD) {
        displayRejectionMessage();
        console.log(predictions);
    } else {
        const itemsHTML = predictions.map(p => {
            let path = p.image_path || '';
            
            const imageUrl = path.startsWith('static/') 
                ? `/${path}` 
                : (path ? `/static/${path}` : 'https://i.imgur.com/ZrvA2aH.png');

            return `
                <div class="prediction-item">
                    <img src="${imageUrl}" alt="Sample for ${p.class_id}" class="prediction-image">
                    <div class="prediction-text-wrapper">
                        <span class="class-id">ID: ${p.class_id}</span>
                        <span class="score">${p.score.toFixed(4)}</span>
                    </div>
                </div>
            `;
        }).join('');
        container.innerHTML = itemsHTML;
    }
}

/**
 * Displays a message indicating that the model could not recognize the character.
 */
function displayRejectionMessage() {
    const container = document.getElementById('confidence-list');
    container.innerHTML = `
        <div class="text-center py-8 px-4">
            <p class="text-lg font-semibold text-gray-700">Character Not Recognized</p>
            <p class="text-sm text-gray-500 mt-1">The model is not confident enough to make a prediction. Please try drawing a clearer character or one from the training set.</p>
        </div>
    `;
}

/**
 * Displays an error message in the results panel.
 * @param {string} message - The error message to display.
 */
function displayError(message) {
    const container = document.getElementById('confidence-list');
    container.innerHTML = `<p class="text-red-600 text-left font-mono text-xs whitespace-pre-wrap bg-red-50 p-4 rounded-lg">${message}</p>`;
}

/**
 * Navigates the user to the 3D embedding space visualization page.
 */
function showEmbeddingSpace() {
    window.location.href = '/space';
}

/**
 * Initializes the model demo page, including the canvas and its event listeners.
 */
function initializeModel() {
    const config = { theme: { extend: {} } };
    document.documentElement.setAttribute('data-tailwind-config', JSON.stringify(config));

    initializeCanvas();

    const canvasEl = document.getElementById('drawing-board');
    canvasEl.addEventListener('mousedown', startDrawing);
    canvasEl.addEventListener('mousemove', draw);
    canvasEl.addEventListener('mouseup', stopDrawing);
    canvasEl.addEventListener('mouseout', stopDrawing);
    canvasEl.addEventListener('touchstart', startDrawing);
    canvasEl.addEventListener('touchmove', draw);
    canvasEl.addEventListener('touchend', stopDrawing);
}

window.onload = initializeModel;