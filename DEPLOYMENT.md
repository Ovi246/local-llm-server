# Deployment Guide for FLUX Image Generation Server

This guide will help you deploy the Python server to Railway.app for use with your Next.js application.

## Prerequisites

1. GitHub account
2. Railway.app account (free)
3. Hugging Face account with access to Stable Diffusion model

## Deployment Steps

### 1. Prepare Your Repository

1. Create a new GitHub repository
2. Push your code to GitHub:
   ```bash
   git init
   git add .
   git commit -m "Initial commit"
   git branch -M main
   git remote add origin https://github.com/yourusername/your-repo-name.git
   git push -u origin main
   ```

### 2. Deploy to Railway.app

1. Go to [Railway.app](https://railway.app/)
2. Sign up or log in
3. Click "New Project"
4. Select "Deploy from GitHub repo"
5. Choose your repository
6. Railway will automatically detect it's a Python project

### 3. Configure Environment Variables

In Railway dashboard:
1. Go to your project
2. Click on your service
3. Go to "Variables" tab
4. Add these variables:
   - `HF_TOKEN` = your Hugging Face token
   - `HF_HOME` = `/tmp/huggingface_cache` (to use Railway's temporary storage)

### 4. Configure Build Settings

Railway should automatically use the requirements.txt file. If not:
1. Go to "Settings" tab
2. In "Build" section, ensure it uses Python buildpack
3. In "Deploy" section, set start command to:
   ```
   python flux_server.py --port=$PORT
   ```

### 5. First Deployment

1. After setting environment variables, Railway will automatically redeploy
2. Wait for deployment to complete (10-15 minutes for first build due to model download)
3. Get your public URL from Railway dashboard

## Usage After Deployment

Once deployed, your API will be available at:
- Health check: `https://your-app-url.railway.app/health`
- Public check: `https://your-app-url.railway.app/public-check`
- Image generation: `https://your-app-url.railway.app/generate` (POST)

## Next.js Integration

In your Next.js app, make requests to:
```javascript
const response = await fetch('https://your-app-url.railway.app/generate', {
  method: 'POST',
  headers: {
    'Content-Type': 'application/json',
  },
  body: JSON.stringify({
    prompt: 'a beautiful landscape',
    steps: 15,
    size: 512
  }),
});

const imageBlob = await response.blob();
// Use the image blob as needed
```

## Important Notes

1. **First deployment takes longer** due to model download (2-5GB)
2. **CPU-only performance**: Image generation takes 30-60 seconds
3. **Free tier limitations**: $5/month credit, sleep after 12 hours of inactivity
4. **Model caching**: Railway may clear cache periodically, causing occasional longer loads

## Troubleshooting

1. **Deployment fails**: Check logs in Railway dashboard
2. **Model loading errors**: Verify HF_TOKEN is set correctly
3. **Memory issues**: Railway free tier has 512MB RAM, may need to optimize further
4. **Slow responses**: This is expected on CPU; consider pre-generating common images

## Alternative: Render.com

If Railway doesn't work, Render.com is an alternative:

1. Go to [Render.com](https://render.com/)
2. Create new Web Service
3. Connect to your GitHub repo
4. Set build command: `pip install -r requirements.txt`
5. Set start command: `python flux_server.py --port=$PORT`
6. Add environment variables in Dashboard > Environment