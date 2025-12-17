import * as THREE from 'three';
import { HandLandmarker, FilesetResolver } from "@mediapipe/tasks-vision";

// --- 1. SETTINGS & STATE ---
const particleCount = 10000;
let handPos = new THREE.Vector3(0, 0, 0);
let handDetected = false;
let currentShape = 'random';

// --- 2. THREE.JS SCENE SETUP ---
const scene = new THREE.Scene();
const camera = new THREE.PerspectiveCamera(75, window.innerWidth / window.innerHeight, 0.1, 1000);
const renderer = new THREE.WebGLRenderer({ antialias: true });
renderer.setSize(window.innerWidth, window.innerHeight);
document.body.appendChild(renderer.domElement);
camera.position.z = 8;

// --- 3. PARTICLE SYSTEM INITIALIZATION ---
const geometry = new THREE.BufferGeometry();
const positions = new Float32Array(particleCount * 3);
const targetArray = new Float32Array(particleCount * 3);
const colors = new Float32Array(particleCount * 3);

for (let i = 0; i < particleCount; i++) {
    const i3 = i * 3;
    // Initial random positions
    positions[i3] = (Math.random() - 0.5) * 15;
    positions[i3+1] = (Math.random() - 0.5) * 15;
    positions[i3+2] = (Math.random() - 0.5) * 15;
    
    // Set initial targets to match initial positions so they don't vanish
    targetArray[i3] = positions[i3];
    targetArray[i3+1] = positions[i3+1];
    targetArray[i3+2] = positions[i3+2];

    colors[i3] = 0.5;
    colors[i3+1] = 0.8;
    colors[i3+2] = 1.0;
}

geometry.setAttribute('position', new THREE.BufferAttribute(positions, 3));
geometry.setAttribute('color', new THREE.BufferAttribute(colors, 3));

const material = new THREE.PointsMaterial({
    size: 0.04,
    vertexColors: true,
    transparent: true,
    blending: THREE.AdditiveBlending,
    depthWrite: false
});

const particles = new THREE.Points(geometry, material);
scene.add(particles);

// --- 4. SHAPE GENERATORS ---
const shapes = {
    random: (i) => ({
        x: (Math.random() - 0.5) * 10,
        y: (Math.random() - 0.5) * 10,
        z: (Math.random() - 0.5) * 10
    }),
    heart: (i) => {
        const t = Math.random() * Math.PI * 2;
        const x = 16 * Math.pow(Math.sin(t), 3);
        const y = 13 * Math.cos(t) - 5 * Math.cos(2*t) - 2 * Math.cos(3*t) - Math.cos(4*t);
        return { x: x * 0.15, y: y * 0.15, z: (Math.random() - 0.5) * 1 };
    },
    saturn: (i) => {
        if (i < 4000) { // The Sphere
            const phi = Math.acos(-1 + (2 * i) / 4000);
            const theta = Math.sqrt(4000 * Math.PI) * phi;
            return { x: Math.cos(theta) * Math.sin(phi) * 2, y: Math.sin(theta) * Math.sin(phi) * 2, z: Math.cos(phi) * 2 };
        } else { // The Rings
            const angle = Math.random() * Math.PI * 2;
            const radius = 3.5 + Math.random() * 1.5;
            return { x: Math.cos(angle) * radius, y: (Math.random() - 0.5) * 0.2, z: Math.sin(angle) * radius };
        }
    }
};

function transitionTo(shapeName) {
    if (currentShape === shapeName) return;
    currentShape = shapeName;
    const colorAttr = geometry.attributes.color;
    
    for (let i = 0; i < particleCount; i++) {
        const pos = shapes[shapeName](i);
        targetArray[i * 3] = pos.x;
        targetArray[i * 3 + 1] = pos.y;
        targetArray[i * 3 + 2] = pos.z;

        // Change color based on shape
        if (shapeName === 'heart') {
            colorAttr.setXYZ(i, 1.0, 0.2, 0.3); // Red/Pink
        } else if (shapeName === 'saturn') {
            colorAttr.setXYZ(i, 1.0, 0.8, 0.4); // Gold
        } else {
            colorAttr.setXYZ(i, 0.4, 0.7, 1.0); // Blue
        }
    }
    colorAttr.needsUpdate = true;
}

// --- 5. MEDIAPIPE SETUP ---
async function initTracking() {
    const vision = await FilesetResolver.forVisionTasks("https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@latest/wasm");
    
    const handLandmarker = await HandLandmarker.createFromOptions(vision, {
        baseOptions: {
            modelAssetPath: `https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task`,
            delegate: "GPU"
        },
        runningMode: "video", 
        numHands: 1
    });

    const video = document.createElement('video');
    // Mirroring the preview so it feels natural like a mirror
    video.style.cssText = "position:fixed; bottom:10px; right:10px; width:150px; z-index:100; transform: scaleX(-1); border-radius: 8px; border: 2px solid white;";
    document.body.appendChild(video);

    // Request camera
    const stream = await navigator.mediaDevices.getUserMedia({ 
        video: { width: 1280, height: 720 } 
    });
    video.srcObject = stream;

    // WAIT for the video metadata to load (fixes your ROI error)
    await new Promise((resolve) => {
        video.onloadedmetadata = () => {
            video.play();
            resolve();
        };
    });

    let lastVideoTime = -1;

    function predict() {
        // Only analyze if the video is actually streaming data
        if (video.readyState >= 2 && video.videoWidth > 0 && video.currentTime !== lastVideoTime) {
            lastVideoTime = video.currentTime;
            
            try {
                const results = handLandmarker.detectForVideo(video, performance.now());
                
                if (results.landmarks && results.landmarks.length > 0) {
                    handDetected = true;
                    const landmarks = results.landmarks[0];
                    
                    // Landmark 8 is the Index Finger Tip
                    // We map 0.0-1.0 to our Three.js coordinate space (-7 to 7)
                    handPos.x = (landmarks[8].x - 0.5) * -15;
                    handPos.y = (landmarks[8].y - 0.5) * -10;

                    // Gesture: Pinch (Distance between Thumb (4) and Index (8))
                    const pinchDist = Math.hypot(
                        landmarks[8].x - landmarks[4].x, 
                        landmarks[8].y - landmarks[4].y
                    );

                    if (pinchDist < 0.05) {
                        transitionTo('saturn');
                    } else if (landmarks[12].y < landmarks[9].y) { // Middle finger up
                        transitionTo('heart');
                    }
                } else {
                    handDetected = false;
                }
            } catch (error) {
                // If a single frame fails, we just skip it rather than crashing
                console.warn("Skipping frame:", error);
            }
        }
        requestAnimationFrame(predict);
    }
    predict();
}

initTracking();

// --- 6. ANIMATION LOOP ---
function animate() {
    requestAnimationFrame(animate);
    
    const posAttr = geometry.attributes.position;
    for (let i = 0; i < particleCount; i++) {
        const i3 = i * 3;

        // 1. Smoothly move toward shape target
        posAttr.array[i3] += (targetArray[i3] - posAttr.array[i3]) * 0.05;
        posAttr.array[i3+1] += (targetArray[i3+1] - posAttr.array[i3+1]) * 0.05;
        posAttr.array[i3+2] += (targetArray[i3+2] - posAttr.array[i3+2]) * 0.05;

        // 2. Add subtle floating noise
        posAttr.array[i3] += Math.sin(Date.now() * 0.001 + i) * 0.002;
        
        // 3. Hand Interaction (Attraction)
        if (handDetected) {
            const dx = handPos.x - posAttr.array[i3];
            const dy = handPos.y - posAttr.array[i3+1];
            const dist = Math.sqrt(dx*dx + dy*dy);
            if (dist < 3) {
                posAttr.array[i3] += dx * 0.02;
                posAttr.array[i3+1] += dy * 0.02;
            }
        }
    }
    
    posAttr.needsUpdate = true;
    particles.rotation.y += 0.002;
    renderer.render(scene, camera);
}

window.addEventListener('resize', () => {
    camera.aspect = window.innerWidth / window.innerHeight;
    camera.updateProjectionMatrix();
    renderer.setSize(window.innerWidth, window.innerHeight);
});

animate();