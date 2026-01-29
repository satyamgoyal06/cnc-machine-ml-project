// ===== Navigation =====
document.addEventListener('DOMContentLoaded', function () {
    // Navigation
    const navItems = document.querySelectorAll('.nav-item');
    const sections = document.querySelectorAll('.section');

    navItems.forEach(item => {
        item.addEventListener('click', () => {
            const sectionId = item.dataset.section;

            // Update nav
            navItems.forEach(nav => nav.classList.remove('active'));
            item.classList.add('active');

            // Update sections
            sections.forEach(section => section.classList.remove('active'));
            document.getElementById(sectionId).classList.add('active');
        });
    });

    // Set current date
    const dateDisplay = document.getElementById('current-date');
    const now = new Date();
    const options = { weekday: 'long', year: 'numeric', month: 'long', day: 'numeric' };
    dateDisplay.textContent = now.toLocaleDateString('en-US', options);

    // Initialize charts
    initCharts();
});

// ===== Charts =====
function initCharts() {
    // Chart.js global defaults
    Chart.defaults.color = '#94a3b8';
    Chart.defaults.borderColor = 'rgba(255, 255, 255, 0.1)';
    Chart.defaults.font.family = "'Inter', sans-serif";

    // Operation Chart (Doughnut) - Real Kaggle data: 91 Cutting, 47 Rapid Movement, 18 Idle
    const operationCtx = document.getElementById('operationChart');
    if (operationCtx) {
        new Chart(operationCtx, {
            type: 'doughnut',
            data: {
                labels: ['Cutting (91 ops)', 'Rapid Movement (47 ops)', 'Idle (18 ops)'],
                datasets: [{
                    data: [0.098, 0.048, 0.019],  // Energy in kWh from real Kaggle data
                    backgroundColor: [
                        'rgba(0, 212, 255, 0.8)',
                        'rgba(245, 158, 11, 0.8)',
                        'rgba(124, 58, 237, 0.8)'
                    ],
                    borderColor: [
                        'rgba(0, 212, 255, 1)',
                        'rgba(245, 158, 11, 1)',
                        'rgba(124, 58, 237, 1)'
                    ],
                    borderWidth: 2,
                    hoverOffset: 10
                }]
            },
            options: {
                responsive: true,
                maintainAspectRatio: true,
                cutout: '65%',
                plugins: {
                    legend: {
                        position: 'bottom',
                        labels: {
                            padding: 20,
                            usePointStyle: true,
                            pointStyle: 'circle'
                        }
                    },
                    tooltip: {
                        backgroundColor: 'rgba(22, 33, 62, 0.95)',
                        titleColor: '#fff',
                        bodyColor: '#94a3b8',
                        borderColor: 'rgba(0, 212, 255, 0.3)',
                        borderWidth: 1,
                        padding: 12,
                        displayColors: true,
                        callbacks: {
                            label: function (context) {
                                const value = context.parsed;
                                const total = context.dataset.data.reduce((a, b) => a + b, 0);
                                const percentage = ((value / total) * 100).toFixed(1);
                                return `${context.label}: ${value.toFixed(4)} kWh (${percentage}%)`;
                            }
                        }
                    }
                }
            }
        });
    }

    // Comparison Chart (Bar) - Real Kaggle data optimization results
    const comparisonCtx = document.getElementById('comparisonChart');
    if (comparisonCtx) {
        new Chart(comparisonCtx, {
            type: 'bar',
            data: {
                labels: ['Energy (kWh)', 'Cost ($×100)', 'Avg Rate ($/kWh × 100)'],
                datasets: [
                    {
                        label: 'FIFO Scheduling',
                        data: [0.88, 12, 13.5],  // Real Kaggle data: 0.88 kWh, $0.12, $0.135/kWh
                        backgroundColor: 'rgba(239, 68, 68, 0.7)',
                        borderColor: 'rgba(239, 68, 68, 1)',
                        borderWidth: 2,
                        borderRadius: 8,
                        barPercentage: 0.6
                    },
                    {
                        label: 'Optimized Scheduling',
                        data: [0.88, 9, 10.0],  // Real Kaggle data: 0.88 kWh, $0.09, $0.10/kWh
                        backgroundColor: 'rgba(16, 185, 129, 0.7)',
                        borderColor: 'rgba(16, 185, 129, 1)',
                        borderWidth: 2,
                        borderRadius: 8,
                        barPercentage: 0.6
                    }
                ]
            },
            options: {
                responsive: true,
                maintainAspectRatio: true,
                plugins: {
                    legend: {
                        position: 'top',
                        labels: {
                            padding: 20,
                            usePointStyle: true,
                            pointStyle: 'circle'
                        }
                    },
                    tooltip: {
                        backgroundColor: 'rgba(22, 33, 62, 0.95)',
                        titleColor: '#fff',
                        bodyColor: '#94a3b8',
                        borderColor: 'rgba(0, 212, 255, 0.3)',
                        borderWidth: 1,
                        padding: 12
                    }
                },
                scales: {
                    x: {
                        grid: {
                            display: false
                        }
                    },
                    y: {
                        beginAtZero: true,
                        grid: {
                            color: 'rgba(255, 255, 255, 0.05)'
                        }
                    }
                }
            }
        });
    }
}


// ===== Gantt Bar Tooltips =====
const ganttBars = document.querySelectorAll('.gantt-bar');
ganttBars.forEach(bar => {
    bar.addEventListener('mouseenter', function (e) {
        const jobId = this.dataset.job;
        // Could add tooltip functionality here
    });
});

// ===== Animate on Scroll =====
const observerOptions = {
    threshold: 0.1,
    rootMargin: '0px 0px -50px 0px'
};

const observer = new IntersectionObserver((entries) => {
    entries.forEach(entry => {
        if (entry.isIntersecting) {
            entry.target.classList.add('animate-in');
        }
    });
}, observerOptions);

document.querySelectorAll('.kpi-card, .chart-card, .viz-card, .insight-card').forEach(el => {
    observer.observe(el);
});

// ===== Number Animation =====
function animateNumber(element, target, duration = 1000) {
    const start = 0;
    const startTime = performance.now();

    function update(currentTime) {
        const elapsed = currentTime - startTime;
        const progress = Math.min(elapsed / duration, 1);
        const easeProgress = 1 - Math.pow(1 - progress, 3); // Ease out cubic

        const current = start + (target - start) * easeProgress;
        element.textContent = current.toLocaleString(undefined, {
            minimumFractionDigits: 2,
            maximumFractionDigits: 2
        });

        if (progress < 1) {
            requestAnimationFrame(update);
        }
    }

    requestAnimationFrame(update);
}

// ===== Keyboard Navigation =====
document.addEventListener('keydown', function (e) {
    const navItems = document.querySelectorAll('.nav-item');
    const activeIndex = Array.from(navItems).findIndex(item => item.classList.contains('active'));

    if (e.key === 'ArrowDown' || e.key === 'ArrowRight') {
        e.preventDefault();
        const nextIndex = (activeIndex + 1) % navItems.length;
        navItems[nextIndex].click();
    } else if (e.key === 'ArrowUp' || e.key === 'ArrowLeft') {
        e.preventDefault();
        const prevIndex = (activeIndex - 1 + navItems.length) % navItems.length;
        navItems[prevIndex].click();
    }
});

// ===== Console Welcome =====
console.log(
    '%c⚡ CNC Energy Optimization Dashboard',
    'color: #00d4ff; font-size: 24px; font-weight: bold;'
);
console.log(
    '%cPowered by Machine Learning | Gradient Boosting Model R² = 0.9824',
    'color: #94a3b8; font-size: 12px;'
);
