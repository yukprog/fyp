/**
 * Creates a basic configuration object for Tailwind CSS.
 * @param {object} userConfig - A user-provided configuration object to extend the default.
 * @returns {object} A Tailwind configuration object.
 */
function initializeTailwind() {
    return {
        config(userConfig = {}) {
            return {
                configUser: userConfig,
                theme: {
                    extend: {
                        colors: {
                            primary: '#111827'
                        }
                    }
                }
            }
        },
        theme(userConfig = {}) {
            return {
                ...this.defaultTheme(),
                ...this.config(userConfig).theme
            }
        },
        defaultTheme() {
            return {
                extend: {}
            }
        }
    }
}

/**
 * Initializes the main landing page by setting up animations and event listeners.
 */
function initialize() {
    const config = initializeTailwind().theme()
    document.documentElement.setAttribute('data-tailwind-config', JSON.stringify(config))
    
    animateMetrics()
    renderBarCharts()
    attachArrowHoverListeners()
    setupImageModal()
}

/**
 * Sets up an IntersectionObserver to trigger metric animations when they become visible.
 */
function animateMetrics() {
    const observer = new IntersectionObserver((entries) => {
        entries.forEach(entry => {
            if (entry.isIntersecting) {
                animateValue('accuracy-value', 0, 95.64, 1800, true)
                animateValue('f1-value', 0, 0.956, 1600, false)
                animateValue('open-set-value', 0, 0.910, 2000, false)
                observer.disconnect()
            }
        })
    }, { threshold: 0.6 })
    
    const performanceSection = document.getElementById('performance')
    if (performanceSection) observer.observe(performanceSection)
}

/**
 * Animates a numerical value from a start to an end point over a duration.
 * @param {string} id - The ID of the HTML element to update.
 * @param {number} start - The starting number.
 * @param {number} end - The ending number.
 * @param {number} duration - The animation duration in milliseconds.
 * @param {boolean} [isPercent=false] - Whether to format the number as a percentage.
 */
function animateValue(id, start, end, duration, isPercent = false) {
    const obj = document.getElementById(id)
    if (!obj) return
    const range = end - start
    let startTimestamp = null
    const step = (timestamp) => {
        if (!startTimestamp) startTimestamp = timestamp
        const progress = Math.min((timestamp - startTimestamp) / duration, 1)
        const value = progress * range + start
        obj.textContent = isPercent ? value.toFixed(1) + '%' : value.toFixed(3)
        if (progress < 1) window.requestAnimationFrame(step)
    }
    window.requestAnimationFrame(step)
}

const accuracyData = [
    { name: "VSSCAM (Proposed Model)", value: 95.64, color: "from-emerald-500 to-teal-500" },
    { name: "VSCAM (Cross-Attn)", value: 91.02, color: "from-purple-500 to-violet-500" },
    { name: "VSAM (Attn)", value: 82.1, color: "from-gray-500 to-slate-500" },
    { name: "Hybrid SSN (Visual Best)", value: 81.43, color: "from-amber-500 to-orange-500" },
    { name: "GNN (Structural Best)", value: 75.45, color: "from-blue-500 to-cyan-500" }
]

const f1Data = [
    { name: "VSSCAM (Proposed Model)", value: 0.956, color: "from-emerald-500 to-teal-500" },
    { name: "VSCAM (Cross-Attn)", value: 0.941, color: "from-purple-500 to-violet-500" },
    { name: "VSAM (Attn)", value: 0.909, color: "from-gray-500 to-slate-500" },
    { name: "Hybrid SSN (Visual Best)", value: 0.818, color: "from-amber-500 to-orange-500" },
    { name: "GNN (Structural Best)", value: 0.757, color: "from-blue-500 to-cyan-500" }
]

/**
 * Renders the bar charts for model accuracy and F1 score comparisons.
 */
function renderBarCharts() {
    const accContainer = document.getElementById('accuracy-bars')
    accContainer.innerHTML = accuracyData.map(item => `
        <div class="flex items-center gap-x-4">
            <div class="w-40 text-right font-medium text-sm text-gray-700">${item.name}</div>
            <div class="flex-1 h-5 bg-gray-200 rounded-3xl overflow-hidden relative">
                <div class="bar-container h-full w-0 bg-gradient-to-r ${item.color}" 
                     data-final-width="${item.value}"></div>
            </div>
            <div class="w-12 font-semibold text-sm">${item.value}%</div>
        </div>
    `).join('')
    
    const f1Container = document.getElementById('f1-bars')
    f1Container.innerHTML = f1Data.map(item => `
        <div class="flex items-center gap-x-4">
            <div class="w-40 text-right font-medium text-sm text-gray-700">${item.name}</div>
            <div class="flex-1 h-5 bg-gray-200 rounded-3xl overflow-hidden relative">
                <div class="bar-container h-full w-0 bg-gradient-to-r ${item.color}" 
                     data-final-width="${item.value * 100}"></div>
            </div>
            <div class="w-12 font-semibold text-sm">${item.value}</div>
        </div>
    `).join('')
}

/**
 * Attaches hover event listeners to arrow buttons to show and hide associated graphs.
 */
function attachArrowHoverListeners() {
    const buttons = document.querySelectorAll('.arrow-btn')
    
    buttons.forEach(btn => {
        const graphId = btn.getAttribute('data-graph')
        const graph = document.getElementById(graphId)
        if (!graph) return
        
        btn.addEventListener('mouseenter', () => {
            graph.style.display = 'block'
            setTimeout(() => {
                graph.classList.add('active')
                animateBars(graph)
            }, 10)
        })
        
        btn.addEventListener('mouseleave', () => {
            graph.classList.remove('active')
            setTimeout(() => {
                if (!graph.classList.contains('active')) graph.style.display = 'none'
            }, 400)
        })
    })
}

/**
 * Animates the width of bar elements within a given graph container.
 * @param {HTMLElement} graph - The container element of the bars to animate.
 */
function animateBars(graph) {
    const bars = graph.querySelectorAll('.bar-container')
    bars.forEach(bar => {
        const final = bar.getAttribute('data-final-width')
        bar.style.width = '0%'
        setTimeout(() => {
            bar.style.width = final + '%'
        }, 80)
    })
}

/**
 * Smoothly scrolls the page to a specified section.
 * @param {string} sectionId - The ID of the section to scroll to.
 */
function smoothScrollTo(sectionId) {
    const element = document.getElementById(sectionId)
    if (element) {
        element.scrollIntoView({
            behavior: 'smooth',
            block: 'start'
        })
    }
}

/**
 * Sets up click event listeners on zoomable images to open a modal.
 */
function setupImageModal() {
    const images = document.querySelectorAll('.zoomable-image');
    images.forEach(img => {
        img.addEventListener('click', () => {
            openImageModal(img.src);
        });
    });
}

/**
 * Creates and displays an image modal with zoom and pan functionality.
 * @param {string} src - The source URL of the image to display in the modal.
 */
function openImageModal(src) {
    document.body.style.overflow = 'hidden';
    document.body.classList.add('body-blur');

    const overlay = document.createElement('div');
    overlay.className = 'image-modal-overlay';

    const content = document.createElement('div');
    content.className = 'image-modal-content';

    const img = document.createElement('img');
    img.src = src;
    img.className = 'image-modal-img';

    const closeBtn = document.createElement('button');
    closeBtn.className = 'image-modal-close';
    closeBtn.innerHTML = '&times;';

    content.appendChild(img);
    overlay.appendChild(content);
    overlay.appendChild(closeBtn);
    document.body.appendChild(overlay);

    setTimeout(() => overlay.classList.add('visible'), 10);

    let scale = 1;
    let isDragging = false;
    let startPos = { x: 0, y: 0 };
    let translatePos = { x: 0, y: 0 };

    const updateTransform = () => {
        img.style.transform = `translate(${translatePos.x}px, ${translatePos.y}px) scale(${scale})`;
    };

    content.addEventListener('wheel', (e) => {
        e.preventDefault();
        const delta = e.deltaY > 0 ? -0.2 : 0.2;
        scale = Math.max(1, scale + delta);
        updateTransform();
    });

    content.addEventListener('mousedown', (e) => {
        e.preventDefault();
        isDragging = true;
        startPos = { x: e.clientX - translatePos.x, y: e.clientY - translatePos.y };
        content.classList.add('grabbing');
    });

    window.addEventListener('mousemove', (e) => {
        if (!isDragging) return;
        e.preventDefault();
        translatePos.x = e.clientX - startPos.x;
        translatePos.y = e.clientY - startPos.y;
        updateTransform();
    });

    window.addEventListener('mouseup', () => {
        isDragging = false;
        content.classList.remove('grabbing');
    });

    const closeModal = () => {
        overlay.classList.remove('visible');
        document.body.classList.remove('body-blur');
        
        window.removeEventListener('mousemove', null);
        window.removeEventListener('mouseup', null);

        setTimeout(() => {
            document.body.removeChild(overlay);
            document.body.style.overflow = 'auto';
        }, 300);
    };

    closeBtn.addEventListener('click', closeModal);
    overlay.addEventListener('click', (e) => {
        if (e.target === overlay) {
            closeModal();
        }
    });
}

window.onload = initialize;