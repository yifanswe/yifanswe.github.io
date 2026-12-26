document.addEventListener('DOMContentLoaded', function () {
  if (!window.renderMathInElement) return;
  renderMathInElement(document.querySelector('.article-content') || document.body, {
    delimiters: [
      {left: '$$', right: '$$', display: true},
      {left: '\\(', right: '\\)', display: false}
    ],
    throwOnError: false
  });
});
