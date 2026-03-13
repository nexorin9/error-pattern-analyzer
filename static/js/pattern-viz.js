/**
 * Error Pattern Visualization Component
 *
 * Provides visualization for error patterns extracted from LLM generations.
 * Features:
 * - Clustering chart showing different error types
 * - Word cloud displaying high-frequency error words
 * - Interactive pattern details on click
 */

class PatternViz {
    constructor(containerId) {
        this.container = document.getElementById(containerId);
        this.data = null;
        this.hoverTimeout = null;
    }

    /**
     * Initialize visualization with data
     * @param {Object} data - The error patterns data
     */
    render(data) {
        if (!data || !data.patterns || data.patterns.length === 0) {
            this.container.innerHTML = '<div class="no-data">暂无错误模式数据，请先提取模式</div>';
            return;
        }

        this.data = data;

        // Clear container
        this.container.innerHTML = '';

        // Create visualization wrapper
        const wrapper = document.createElement('div');
        wrapper.className = 'pattern-viz-wrapper';

        // Build visualizations
        wrapper.appendChild(this.createClusterChart(data.patterns));
        wrapper.appendChild(this.createWordCloud(data.patterns));

        this.container.appendChild(wrapper);
    }

    /**
     * Create cluster chart showing error type distribution
     */
    createClusterChart(patterns) {
        const chart = document.createElement('div');
        chart.className = 'cluster-chart';

        // Group patterns by category
        const categoryCounts = {};
        patterns.forEach(p => {
            const cat = p.category || 'unknown';
            categoryCounts[cat] = (categoryCounts[cat] || 0) + 1;
        });

        // Get max count for scaling
        const maxCount = Math.max(...Object.values(categoryCounts));

        // Build HTML
        let html = '<div class="chart-header">错误类型分布</div>';
        html += '<div class="bar-chart-container">';

        Object.entries(categoryCounts).forEach(([category, count], index) => {
            const percentage = (count / patterns.length) * 100;
            const barHeight = Math.max(20, (count / maxCount) * 80); // Scale height
            html += `
                <div class="bar-row" data-category="${category}">
                    <span class="bar-label">${this.formatCategoryName(category)}</span>
                    <div class="bar-container">
                        <div class="bar" style="
                            width: ${percentage}%;
                            background-color: var(--cluster-color-${index % 6});
                            height: ${barHeight}px;
                        "></div>
                    </div>
                    <span class="bar-value">${count}</span>
                </div>
            `;
        });

        html += '</div>';

        // Add category colors style
        const styles = `
            :host { --cluster-color-0: #3498db; --cluster-color-1: #e74c3c;
                    --cluster-color-2: #2ecc71; --cluster-color-3: #f39c12;
                    --cluster-color-4: #9b59b6; --cluster-color-5: #1abc9c; }
            .bar-row { display: flex; align-items: center; margin-bottom: 8px; }
            .bar-label { width: 120px; font-size: 0.85rem; text-align: right; padding-right: 10px; }
            .bar-container { flex: 1; background-color: #ecf0f1; border-radius: 4px; overflow: hidden; height: 20px; }
            .bar { border-radius: 4px; transition: opacity 0.3s; }
            .bar-value { width: 50px; font-size: 0.85rem; text-align: left; padding-left: 10px; }
        `;
        html += `<style>${styles}</style>`;

        chart.innerHTML = html;
        return chart;
    }

    /**
     * Create word cloud showing high-frequency error words
     */
    createWordCloud(patterns) {
        const cloud = document.createElement('div');
        cloud.className = 'word-cloud';

        // Extract common words from patterns
        const wordCounts = {};
        patterns.forEach(p => {
            const text = p.pattern_description || '';
            const words = text.split(/\s+/).filter(w => w.length > 3);
            words.forEach(w => {
                wordCounts[w] = (wordCounts[w] || 0) + 1;
            });
        });

        // Sort by count and get top words
        const sortedWords = Object.entries(wordCounts)
            .sort((a, b) => b[1] - a[1])
            .slice(0, 15);

        // Build word cloud HTML
        let html = '<div class="cloud-header">高频错误词汇</div>';
        html += '<div class="word-cloud-container">';

        sortedWords.forEach(([word, count], index) => {
            const fontSize = Math.min(24, Math.max(12, 12 + (count / sortedWords[0][1]) * 12));
            const opacity = 0.3 + (count / sortedWords[0][1]) * 0.7;
            html += `<span class="word-item" style="font-size: ${fontSize}px; opacity: ${opacity};" data-word="${word}">
                ${this.escapeHtml(word)}
            </span>`;
        });

        html += '</div>';
        cloud.innerHTML = html;

        // Add click handler for word details
        cloud.addEventListener('click', (e) => {
            const target = e.target.closest('.word-item');
            if (target && this.data) {
                this.showWordDetails(target.dataset.word);
            }
        });

        return cloud;
    }

    /**
     * Show detailed pattern info when clicking on a word
     */
    showWordDetails(word) {
        // Find patterns containing this word
        const matchingPatterns = this.data.patterns.filter(p =>
            (p.pattern_description || '').toLowerCase().includes(word.toLowerCase())
        );

        if (matchingPatterns.length > 0) {
            let html = `<div class="pattern-details"><h4>模式详情: ${this.escapeHtml(word)}</h4>`;
            matchingPatterns.forEach((p, i) => {
                html += `
                    <div class="detail-item">
                        <strong>类别:</strong> ${this.formatCategoryName(p.category || 'unknown')}
                        <br><strong>置信度:</strong> ${(p.confidence * 100).toFixed(1)}%
                        <br><strong>描述:</strong> ${this.escapeHtml(p.pattern_description || 'N/A')}
                    </div>
                `;
            });
            html += '</div>';
            alert(html);
        }
    }

    /**
     * Format category name for display
     */
    formatCategoryName(category) {
        if (!category) return '未分类';
        // Capitalize first letter and replace underscores
        return category.replace(/_/g, ' ').replace(/\b\w/g, c => c.toUpperCase());
    }

    /**
     * Escape HTML special characters
     */
    escapeHtml(text) {
        const div = document.createElement('div');
        div.textContent = text;
        return div.innerHTML;
    }
}

// Initialize on page load
document.addEventListener('DOMContentLoaded', () => {
    // Only initialize if element exists
    const container = document.getElementById('patternVizContainer');
    if (container) {
        window.patternViz = new PatternViz('patternVizContainer');

        // Expose for external use
        window.updatePatternViz = function(data) {
            window.patternViz.render(data);
        };
    }
});

// Export for module usage
if (typeof module !== 'undefined' && module.exports) {
    module.exports = PatternViz;
}
