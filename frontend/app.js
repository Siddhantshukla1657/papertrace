// app.js - Frontend interactions for Academic Research Assistant
const API_BASE_URL = 'http://localhost:8000';

// DOM Elements
const chatHistory = document.getElementById('chat-history');
const chatForm = document.getElementById('chat-form');
const queryInput = document.getElementById('query-input');
const thinkingIndicator = document.getElementById('thinking-indicator');
const btnNewSession = document.getElementById('btn-new-session');
const pdfUpload = document.getElementById('pdf-upload');
const fileLabel = document.getElementById('file-label');
const citationStyleSelect = document.getElementById('citation-style');

// --- API Calls ---

async function sendQuery(query, mode, citationStyle) {
    try {
        setThinking(true);
        const response = await fetch(`${API_BASE_URL}/query`, {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json',
            },
            body: JSON.stringify({
                query: query,
                mode: mode,
                citation_style: citationStyle,
                memory_limit: 5
            })
        });

        if (!response.ok) {
            throw new Error(`HTTP error! status: ${response.status}`);
        }

        const data = await response.json();
        return data;
    } catch (error) {
        console.error('Error querying agent:', error);
        return { answer: "Sorry, I encountered an error. Is the backend running?", error: true };
    } finally {
        setThinking(false);
    }
}

async function uploadPdf(file) {
    try {
        fileLabel.classList.add('uploading');
        fileLabel.innerHTML = '<i class="ph ph-spinner ph-spin"></i> Uploading...';
        
        const formData = new FormData();
        formData.append('file', file);

        const response = await fetch(`${API_BASE_URL}/upload-pdf`, {
            method: 'POST',
            body: formData
        });

        if (!response.ok) {
            throw new Error(`HTTP error! status: ${response.status}`);
        }

        const data = await response.json();
        fileLabel.classList.remove('uploading');
        fileLabel.innerHTML = `<i class="ph ph-check-circle" style="color:var(--success)"></i> ${file.name}`;
        
        return data;
    } catch (error) {
        console.error('Error uploading PDF:', error);
        fileLabel.classList.remove('uploading');
        fileLabel.innerHTML = `<i class="ph ph-warning-circle" style="color:red"></i> Upload Failed`;
        return null;
    }
}

async function resetSession() {
    try {
        await fetch(`${API_BASE_URL}/reset`, { method: 'DELETE' });
        // Clear chat history in UI
        chatHistory.innerHTML = `
        <div class="message system-message glass-message">
            <div class="avatar"><i class="ph-fill ph-robot"></i></div>
            <div class="message-content">
                <h3>Session Reset</h3>
                <p>Memory cleared. How can I help you today?</p>
            </div>
        </div>`;
    } catch (error) {
        console.error("Failed to reset session:", error);
    }
}

// --- UI Updates ---

function setThinking(isThinking) {
    if (isThinking) {
        thinkingIndicator.classList.remove('hidden');
        queryInput.disabled = true;
    } else {
        thinkingIndicator.classList.add('hidden');
        queryInput.disabled = false;
        queryInput.focus();
    }
}

function appendMessage(role, content, extraData = null) {
    const msgDiv = document.createElement('div');
    msgDiv.className = `message ${role}-message glass-message`;

    let avatarIcon = role === 'human' ? 'ph-user' : 'ph-robot';
    
    // Construct HTML for the main text
    // Replace limited markdown with HTML (bold and newlines)
    let formattedContent = content.replace(/\*\*(.*?)\*\*/g, '<strong>$1</strong>');
    formattedContent = formattedContent.replace(/\n/g, '<br>');

    let extraHTML = '';
    
    // Extra Data rendering for Agent
    if (role === 'system' && extraData && !extraData.error) {
        
        // Render Citations
        if (extraData.citations && extraData.citations.length > 0) {
            extraHTML += `<div class="result-section">
                <h4><i class="ph ph-books"></i> Citations</h4>`;
            extraData.citations.forEach(c => {
                extraHTML += `<div class="citation-box">${c}</div>`;
            });
            extraHTML += `</div>`;
        }
        
        // Render Gaps
        if (extraData.research_gaps && extraData.research_gaps.length > 5) {
            extraHTML += `<div class="result-section">
                <h4><i class="ph ph-target"></i> Research Gaps / Analysis</h4>
                <p>${extraData.research_gaps.replace(/\*\*(.*?)\*\*/g, '<strong>$1</strong>').replace(/\n/g, '<br>')}</p>
            </div>`;
        }

        // Render Follow-ups
        if (extraData.suggested_questions && extraData.suggested_questions.length > 0) {
            extraHTML += `<div class="result-section">
                <h4><i class="ph ph-chat-centered-text"></i> Suggested Follow-ups</h4>
                <div class="quick-prompts">`;
            
            // Try separating by newlines or use string directly if it's text
            let qs = extraData.suggested_questions;
            if (typeof qs === 'string') {
               // Simple split if the LLM returned a block of text
               qs = qs.split('\n').filter(q => q.trim().length > 5);
            }
            
            qs.forEach(q => {
                // simple cleanup of markdown list numbers
                let cleanQ = q.replace(/^[\d\.\-\*]\s*/, '').replace(/\"/g, '&quot;');
                if(cleanQ.trim().length > 0) {
                    extraHTML += `<button class="quick-prompt-btn" onclick="document.getElementById('query-input').value='${cleanQ}'; submitQuery();">${cleanQ}</button>`;
                }
            });
            extraHTML += `</div></div>`;
        }
    }

    msgDiv.innerHTML = `
        <div class="avatar"><i class="ph-fill ${avatarIcon}"></i></div>
        <div class="message-content">
            <p>${formattedContent}</p>
            ${extraHTML}
        </div>
    `;

    chatHistory.appendChild(msgDiv);
    
    // Scroll to bottom
    chatHistory.scrollTop = chatHistory.scrollHeight;
}

// Global handler so inline buttons can use it
window.submitQuery = async function(e) {
    if (e) e.preventDefault();
    
    const query = queryInput.value.trim();
    if (!query) return;

    // Clear input
    queryInput.value = '';
    
    // Determine mode
    // Simple heuristic: if a pdf is uploaded and there's a specific question, maybe PDF mode.
    // By default, let LangGraph's Router decide, so we just send 'search' and rely on backend router.
    // As per PRD Phase 2 context: Router Node classifies intent.
    const mode = 'search'; 
    const style = citationStyleSelect.value;

    // Add user message to UI
    appendMessage('human', query);

    // Call API
    const responseData = await sendQuery(query, mode, style);
    
    // Add agent response to UI
    appendMessage('system', responseData.answer, responseData);
}

// --- Event Listeners ---

chatForm.addEventListener('submit', window.submitQuery);

btnNewSession.addEventListener('click', resetSession);

pdfUpload.addEventListener('change', async (e) => {
    const file = e.target.files[0];
    if (!file) return;
    
    const result = await uploadPdf(file);
    if (result) {
        appendMessage('system', `I've successfully read the PDF: **${file.name}**.\n\nYou can now ask me questions about its methodology, findings, or content.`);
        // Note: Graph backend should be handling intent classification
    }
});
