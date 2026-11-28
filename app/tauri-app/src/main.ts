const input = document.getElementById('url-input') as HTMLInputElement;
const btn = document.getElementById('go-btn') as HTMLButtonElement;
const iframe = document.getElementById('browser-view') as HTMLIFrameElement;

function navigate() {
  let url = input.value.trim();
  if (!url) return;
  
  // http 안 붙이고 치면 시콘 님이 똑똑하게 붙여줌!
  if (!url.startsWith('http://') && !url.startsWith('https://')) {
    url = 'https://' + url;
  }
  iframe.src = url;
  input.value = url;
}

btn.addEventListener('click', navigate);

input.addEventListener('keypress', (e) => {
  if (e.key === 'Enter') {
    navigate();
  }
});