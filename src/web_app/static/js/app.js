/**
 * Smart Product Pricing Challenge - Client-side JavaScript
 * Handles Amazon dataset integration and enhanced UI interactions
 */

document.addEventListener('DOMContentLoaded', function() {
    // Initialize Amazon products data if available
    const amazonDataElement = document.getElementById('amazon-products-data');
    let amazonProducts = [];
    
    if (amazonDataElement) {
        try {
            amazonProducts = JSON.parse(amazonDataElement.textContent);
            console.log('Loaded Amazon products data:', amazonProducts.length);
        } catch (e) {
            console.warn('Failed to parse Amazon products data:', e);
        }
    }
    
    // Enhanced form handling for price prediction
    const predictionForm = document.getElementById('predictionForm');
    if (predictionForm) {
        predictionForm.addEventListener('submit', function(event) {
            const submitBtn = predictionForm.querySelector('button[type="submit"]');
            if (submitBtn) {
                // Show loading state
                const originalHTML = submitBtn.innerHTML;
                submitBtn.innerHTML = '<i class="fas fa-spinner fa-spin"></i> Predicting...';
                submitBtn.disabled = true;
                
                // Reset button after 5 seconds as fallback
                setTimeout(() => {
                    submitBtn.innerHTML = originalHTML;
                    submitBtn.disabled = false;
                }, 5000);
            }
        });
    }
    
    // Product image error handling
    const productImages = document.querySelectorAll('img[src*="amazon.com"]');
    productImages.forEach(img => {
        img.addEventListener('error', function() {
            this.style.display = 'none';
            const placeholder = document.createElement('div');
            placeholder.className = 'd-flex align-items-center justify-content-center bg-light';
            placeholder.style.cssText = 'height: 120px; border-radius: 0.375rem;';
            placeholder.innerHTML = '<i class="fas fa-image text-muted"></i>';
            this.parentNode.insertBefore(placeholder, this);
        });
    });
    
    // Smooth scrolling for anchor links
    const anchorLinks = document.querySelectorAll('a[href^="#"]');
    anchorLinks.forEach(link => {
        link.addEventListener('click', function(e) {
            e.preventDefault();
            const targetId = this.getAttribute('href').substring(1);
            const targetElement = document.getElementById(targetId);
            if (targetElement) {
                targetElement.scrollIntoView({ behavior: 'smooth' });
            }
        });
    });
    
    // Enhanced search functionality for products page
    const searchForm = document.querySelector('form[method="GET"]');
    if (searchForm) {
        const searchInput = searchForm.querySelector('input[name="q"]');
        if (searchInput) {
            // Add search suggestions or auto-complete here if needed
            searchInput.addEventListener('input', debounce(function() {
                // Potential for live search suggestions
            }, 300));
        }
    }
    
    // Tooltip initialization for Bootstrap (if any)
    const tooltipTriggerList = [].slice.call(document.querySelectorAll('[data-bs-toggle="tooltip"]'));
    tooltipTriggerList.map(function (tooltipTriggerEl) {
        return new bootstrap.Tooltip(tooltipTriggerEl);
    });
});

// Utility function for debouncing
function debounce(func, wait) {
    let timeout;
    return function executedFunction(...args) {
        const later = () => {
            clearTimeout(timeout);
            func(...args);
        };
        clearTimeout(timeout);
        timeout = setTimeout(later, wait);
    };
}

// Global functions for template use
window.fillAmazonProductFromData = function(button) {
    const catalogContent = button.getAttribute('data-catalog-content');
    const imageLink = button.getAttribute('data-image-link');
    
    if (catalogContent) {
        const catalogTextarea = document.getElementById('catalog_content');
        const imageLinkInput = document.getElementById('image_link');
        
        if (catalogTextarea) {
            catalogTextarea.value = catalogContent;
        }
        if (imageLinkInput) {
            imageLinkInput.value = imageLink || '';
        }
        
        // Scroll to form
        if (catalogTextarea) {
            catalogTextarea.scrollIntoView({ behavior: 'smooth' });
            catalogTextarea.focus();
        }
    }
};

// Handle product selection from other pages
window.addEventListener('load', function() {
    const urlParams = new URLSearchParams(window.location.search);
    const productId = urlParams.get('predict');
    
    if (productId && sessionStorage.getItem('productData')) {
        try {
            const productData = JSON.parse(sessionStorage.getItem('productData'));
            
            const catalogTextarea = document.getElementById('catalog_content');
            const imageLinkInput = document.getElementById('image_link');
            
            if (catalogTextarea && imageLinkInput) {
                catalogTextarea.value = productData.catalog_content || '';
                imageLinkInput.value = productData.image_link || '';
                
                // Scroll to form and clear stored data
                catalogTextarea.scrollIntoView({ behavior: 'smooth' });
                sessionStorage.removeItem('productData');
            }
        } catch (e) {
            console.warn('Failed to load stored product data:', e);
            sessionStorage.removeItem('productData');
        }
    }
});