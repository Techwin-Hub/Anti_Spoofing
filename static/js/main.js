document.addEventListener("DOMContentLoaded", () => {
    // --- Register Page Logic ---
    const registerContainer = document.querySelector('.register-container');
    if (registerContainer) {
        const video = document.getElementById('video');
        const canvas = document.getElementById('canvas');
        const nameInput = document.getElementById('name');
        const registerButton = document.getElementById('register-button');
        const statusDiv = document.getElementById('status');

        navigator.mediaDevices.getUserMedia({ video: true })
            .then(stream => {
                video.srcObject = stream;
            })
            .catch(err => {
                console.error("Error accessing webcam:", err);
                statusDiv.textContent = "Error accessing webcam. Please grant permission.";
            });

        registerButton.addEventListener('click', () => {
            const name = nameInput.value.trim();
            if (!name) {
                statusDiv.textContent = "Please enter a name.";
                return;
            }

            const context = canvas.getContext('2d');
            context.drawImage(video, 0, 0, canvas.width, canvas.height);
            const imageData = canvas.toDataURL('image/jpeg');

            const formData = new FormData();
            formData.append('name', name);
            formData.append('image', imageData);

            statusDiv.textContent = "Registering...";
            fetch('/api/register', {
                method: 'POST',
                body: formData
            })
            .then(response => response.json())
            .then(data => {
                if (data.success) {
                    statusDiv.textContent = data.message;
                } else {
                    statusDiv.textContent = `Error: ${data.error}`;
                }
            })
            .catch(err => {
                console.error("Registration failed:", err);
                statusDiv.textContent = "Registration failed. See console for details.";
            });
        });
    }

    // --- Recognize Page Logic ---
    const recognizeContainer = document.querySelector('.recognize-container');
    if (recognizeContainer) {
        const video = document.getElementById('video');
        const canvas = document.getElementById('canvas');
        const recognizeStatus = document.getElementById('status');
        const recognizeName = document.getElementById('name');

        navigator.mediaDevices.getUserMedia({ video: true })
            .then(stream => {
                video.srcObject = stream;
            })
            .catch(err => {
                console.error("Error accessing webcam:", err);
                if (recognizeStatus) recognizeStatus.textContent = "Error accessing webcam. Please grant permission.";
            });

        setInterval(() => {
            if (!video || !video.srcObject) return;

            const context = canvas.getContext('2d');
            context.drawImage(video, 0, 0, canvas.width, canvas.height);
            const imageData = canvas.toDataURL('image/jpeg');

            const formData = new FormData();
            formData.append('image', imageData);

            fetch('/api/recognize', {
                method: 'POST',
                body: formData
            })
            .then(response => response.json())
            .then(data => {
                if (data.success) {
                    recognizeName.textContent = data.name;
                    recognizeStatus.textContent = data.status || '';
                }
            })
            .catch(err => console.error("Recognition error:", err));

        }, 2000); // Send frame every 2 seconds
    }

    // --- Attendance Page Logic ---
    const attendanceTable = document.getElementById('attendance-table')?.querySelector('tbody');
    if (attendanceTable) {
        fetch('/api/attendance')
            .then(response => response.json())
            .then(data => {
                if (!Array.isArray(data)) {
                    console.error("Attendance data is not an array:", data);
                    return;
                }
                attendanceTable.innerHTML = ''; // Clear existing
                data.forEach(record => {
                    const row = document.createElement('tr');
                    const tsCell = document.createElement('td');
                    tsCell.textContent = record.timestamp;
                    const nameCell = document.createElement('td');
                    nameCell.textContent = record.name;
                    row.appendChild(tsCell);
                    row.appendChild(nameCell);
                    attendanceTable.appendChild(row);
                });
            })
            .catch(err => console.error("Failed to load attendance:", err));
    }
});