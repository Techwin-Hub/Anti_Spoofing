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

    // --- Manage Users Page Logic ---
    const userListContainer = document.getElementById('user-list');
    if (userListContainer) {
        const statusDiv = document.getElementById('status');

        function loadUsers() {
            fetch('/api/users')
                .then(response => response.json())
                .then(data => {
                    if (!Array.isArray(data)) {
                        console.error("User data is not an array:", data);
                        return;
                    }
                    userListContainer.innerHTML = '';
                    data.forEach(user => {
                        const card = document.createElement('div');
                        card.className = 'user-card';

                        const img = document.createElement('img');
                        img.src = `/data/${user.profile_image}`;
                        img.alt = user.name;

                        const name = document.createElement('p');
                        name.textContent = user.name;

                        const deleteBtn = document.createElement('button');
                        deleteBtn.textContent = 'Delete';
                        deleteBtn.className = 'delete-button';
                        deleteBtn.addEventListener('click', () => deleteUser(user.name));

                        card.appendChild(img);
                        card.appendChild(name);
                        card.appendChild(deleteBtn);
                        userListContainer.appendChild(card);
                    });
                })
                .catch(err => console.error("Failed to load users:", err));
        }

        function deleteUser(name) {
            if (!confirm(`Are you sure you want to delete ${name}?`)) {
                return;
            }

            const formData = new FormData();
            formData.append('name', name);

            fetch('/api/delete_user', {
                method: 'POST',
                body: formData
            })
            .then(response => response.json())
            .then(data => {
                if (data.success) {
                    statusDiv.textContent = data.message;
                    loadUsers(); // Refresh the list
                } else {
                    statusDiv.textContent = `Error: ${data.error}`;
                }
            })
            .catch(err => {
                console.error("Delete failed:", err);
                statusDiv.textContent = "Delete failed. See console for details.";
            });
        }

        loadUsers();
    }
});