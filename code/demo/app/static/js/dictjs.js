let currentPage = 1;
const ITEMS_PER_PAGE = 50;
let currentFilteredSamples = [];

let modalContainer, modalContent, modalCloseButton, modalId, modalDataset, modalImg, modalSkeletonImg, modalSkeletonPlaceholder;

/**
 * Renders the image cards for a specific page of samples.
 * @param {Array} samplesToRender - The complete list of samples to paginate through.
 * @param {number} page - The page number to display.
 */
function renderCards(samplesToRender, page) {
    const container = document.getElementById('grid-container');
    const noResultsEl = document.getElementById('no-results');
    container.innerHTML = '';

    if (samplesToRender.length === 0) {
        noResultsEl.classList.remove('hidden');
        container.classList.add('hidden');
    } else {
        noResultsEl.classList.add('hidden');
        container.classList.remove('hidden');
    }

    const startIndex = (page - 1) * ITEMS_PER_PAGE;
    const endIndex = startIndex + ITEMS_PER_PAGE;
    const pageItems = samplesToRender.slice(startIndex, endIndex);

    pageItems.forEach((sample, index) => {
        const imageUrl = `/static/${sample.path}`;
        const fullIndex = startIndex + index;
        const cardHTML = `
            <div onclick="openModalByIndex(${fullIndex})" class="card bg-white rounded-3xl overflow-hidden shadow-sm border border-gray-100 cursor-pointer">
                <img src="${imageUrl}" alt="Sample for ${sample.id}" class="w-full aspect-square object-cover pointer-events-none">
                <div class="p-6 pointer-events-none">
                    <div class="font-semibold text-xl text-gray-900">ID: ${sample.id}</div>
                    <div class="text-gray-600 mt-1">Dataset: ${sample.dataset}</div>
                </div>
            </div>`;
        container.innerHTML += cardHTML;
    });
}

/**
 * Renders the pagination controls (Previous/Next buttons and page info).
 * @param {Array} samplesToRender - The list of samples being paginated.
 * @param {number} page - The current page number.
 */
function renderPaginationControls(samplesToRender, page) {
    const controlsContainer = document.getElementById('pagination-controls');
    controlsContainer.innerHTML = ''; 
    const totalPages = Math.ceil(samplesToRender.length / ITEMS_PER_PAGE);
    if (totalPages <= 1) return;

    const prevButton = document.createElement('button');
    prevButton.innerText = 'Previous';
    prevButton.disabled = page === 1;
    prevButton.className = 'px-4 py-2 bg-white border border-gray-300 rounded-md text-sm font-medium text-gray-700 hover:bg-gray-50 disabled:opacity-50 disabled:cursor-not-allowed';
    prevButton.onclick = () => {
        currentPage--;
        updateView();
    };

    const pageInfo = document.createElement('span');
    pageInfo.innerText = `Page ${page} of ${totalPages}`;
    pageInfo.className = 'text-sm text-gray-600';

    const nextButton = document.createElement('button');
    nextButton.innerText = 'Next';
    nextButton.disabled = page === totalPages;
    nextButton.className = 'px-4 py-2 bg-white border border-gray-300 rounded-md text-sm font-medium text-gray-700 hover:bg-gray-50 disabled:opacity-50 disabled:cursor-not-allowed';
    nextButton.onclick = () => {
        currentPage++;
        updateView();
    };
    controlsContainer.append(prevButton, pageInfo, nextButton);
}

/**
 * Main function to update the view by re-rendering cards and pagination.
 */
function updateView() {
    renderCards(currentFilteredSamples, currentPage);
    renderPaginationControls(currentFilteredSamples, currentPage);
    window.scrollTo(0, 0);
}

/**
 * Opens the modal with data from a specific sample by its index in the filtered list.
 * @param {number} index - The index of the sample in `currentFilteredSamples`.
 */
function openModalByIndex(index) {
    const sample = currentFilteredSamples[index];
    if (!sample) return;

    modalId.textContent = `ID: ${sample.id}`;
    modalDataset.textContent = `Dataset: ${sample.dataset}`;
    modalImg.src = `/static/${sample.path}`;
    
    if (sample.skeleton_path) {
        modalSkeletonImg.src = `/static/${sample.skeleton_path}`;
        modalSkeletonImg.classList.remove('hidden');
        modalSkeletonPlaceholder.classList.add('hidden');
    } else {
        modalSkeletonImg.classList.add('hidden');
        modalSkeletonPlaceholder.classList.remove('hidden');
    }
    
    modalContainer.classList.remove('hidden');
    document.body.style.overflow = 'hidden';
}

/**
 * Closes the details modal.
 */
function closeModal() {
    modalContainer.classList.add('hidden');
    document.body.style.overflow = 'auto';
}

/**
 * Initializes the dictionary page, setting up event listeners and the initial view.
 */
function initializeDictionary() {
    if (typeof samples === 'undefined' || !Array.isArray(samples)) {
        console.error('Samples data is not available.');
        return;
    }

    const searchInput = document.getElementById('search-input');
    modalContainer = document.getElementById('modal-container');
    modalContent = document.getElementById('modal-content');
    modalCloseButton = document.getElementById('modal-close-button');
    modalId = document.getElementById('modal-id');
    modalDataset = document.getElementById('modal-dataset');
    modalImg = document.getElementById('modal-img');
    modalSkeletonImg = document.getElementById('modal-skeleton-img');
    modalSkeletonPlaceholder = document.getElementById('modal-skeleton-placeholder');

    if (!searchInput || !modalContainer || !modalCloseButton) {
        console.error("Initialization failed: One or more required HTML elements were not found. Please check your HTML file for correct IDs.");
        return;
    }

    currentFilteredSamples = samples;
    updateView();

    searchInput.addEventListener('input', (event) => {
        const query = event.target.value.toLowerCase().trim();
        currentFilteredSamples = !query ? samples : samples.filter(s =>
            s.id.toLowerCase().includes(query) ||
            s.dataset.toLowerCase().includes(query)
        );
        currentPage = 1;
        updateView();
    });

    modalCloseButton.addEventListener('click', closeModal);
    modalContainer.addEventListener('click', (event) => {
        if (event.target === modalContainer) {
            closeModal();
        }
    });
    document.addEventListener('keydown', (event) => {
        if (event.key === 'Escape' && !modalContainer.classList.contains('hidden')) {
            closeModal();
        }
    });
}

document.addEventListener('DOMContentLoaded', initializeDictionary);