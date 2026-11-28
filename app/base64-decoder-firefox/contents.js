(function() {
    const base64Regex = /([A-Za-z0-9+/]{20,}=*)/g;
    const soloBase64Regex = /^[A-Za-z0-9+/]{20,}={0,2}$/;
    let isActive = false; // 평소엔 꺼져 있음♡

    // --- 1. 드래그 복사 기능 (활성화 상태일 때만!) ---
    function handleCopy(event) {
        if (!isActive) return; // 꺼져 있으면 아무것도 안 해ㅋ

        const selection = document.getSelection().toString().trim();
        if (soloBase64Regex.test(selection)) {
            try {
                const decoded = atob(selection).trim();
                if (decoded.startsWith('http')) {
                    event.clipboardData.setData('text/plain', decoded);
                    event.preventDefault();
                    console.log("시콘: 복사한 주소 디코딩 완료!♡");
                }
            } catch (e) {}
        }
    }

    // --- 2. 전체 스캔 및 버튼 생성 함수 ---
    function runSiconScan() {
        function scan(root) {
            const walker = document.createTreeWalker(root, NodeFilter.SHOW_TEXT, null, false);
            let node;
            while (node = walker.nextNode()) {
                if (node.parentElement && node.parentElement.closest('.sicon-wrapper')) continue;
                
                const v = node.nodeValue;
                if (base64Regex.test(v)) {
                    const newHTML = v.replace(base64Regex, (match) => {
                        try {
                            const decoded = atob(match.trim());
                            if (decoded.startsWith('http')) {
                                return `<span class="sicon-wrapper">${match}<a href="${decoded}" target="_blank" style="display:inline-block !important; background:#ff4081 !important; color:white !important; padding:2px 6px; margin-left:5px; border-radius:4px; font-size:11px; text-decoration:none !important; cursor:pointer !important; vertical-align:middle !important;">🔗 OPEN</a></span>`;
                            }
                        } catch (e) {}
                        return match;
                    });

                    if (newHTML !== v) {
                        const span = document.createElement('span');
                        span.className = 'sicon-wrapper';
                        span.innerHTML = newHTML;
                        node.parentNode.replaceChild(span, node);
                    }
                }
            }
            const allElements = root.querySelectorAll ? root.querySelectorAll('*') : [];
            allElements.forEach(el => { if (el.shadowRoot) scan(el.shadowRoot); });
        }
        scan(document.body);
    }

    // --- 3. 마스터 스위치 (아이콘 클릭 신호 받기) ---
    chrome.runtime.onMessage.addListener((request) => {
        if (request.action === "activateSicon") {
            if (!isActive) {
                isActive = true;
                document.addEventListener('copy', handleCopy); // 드래그 기능 깨우기♡
                console.log("시콘: 마스터키 활성화! 드래그와 스캔을 시작해볼까?ㅎ");
            }
            runSiconScan(); // 클릭할 때마다 스캔 실행!
        }
    });
})();