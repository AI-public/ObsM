// main.cpp
#define SDL_MAIN_HANDLED
#include <SDL.h>
#include <SDL_ttf.h>
#include <opencv2/opencv.hpp>
#include <iostream>
#include <thread>
#include <atomic>
#include <mutex>
#include <condition_variable>
#include <cmath>
#include "controls.h" // Ensure this header defines Slider and RotaryKnob classes appropriately

// Define color scheme
const SDL_Color backgroundColor = { 73, 87, 133, 255 };
const SDL_Color buttonColor = { 73, 87, 133, 255 };
const SDL_Color hoverColor = { 33, 47, 93, 255 };

// Define text color (white)
const SDL_Color textColor = { 255, 255, 255, 255 }; // White color

// Global font variable for controls.cpp
TTF_Font* font = nullptr;

// Compute DFT magnitude
cv::Mat computeDFTMagnitude(const cv::Mat& inputImage) {
    if (inputImage.empty()) {
        std::cerr << "Error: Input image is empty in computeDFTMagnitude." << std::endl;
        return cv::Mat();
    }

    cv::Mat padded;
    int m = cv::getOptimalDFTSize(inputImage.rows);
    int n = cv::getOptimalDFTSize(inputImage.cols);
    cv::copyMakeBorder(inputImage, padded, 0, m - inputImage.rows, 0, n - inputImage.cols, cv::BORDER_CONSTANT, cv::Scalar::all(0));

    cv::Mat planes[] = { cv::Mat_<float>(padded), cv::Mat::zeros(padded.size(), CV_32F) };
    cv::Mat complexI;
    cv::merge(planes, 2, complexI);

    cv::dft(complexI, complexI);

    cv::split(complexI, planes);
    cv::magnitude(planes[0], planes[1], planes[0]);
    cv::Mat magI = planes[0];

    magI += cv::Scalar::all(1);
    cv::log(magI, magI);

    magI = magI(cv::Rect(0, 0, magI.cols & -2, magI.rows & -2));

    int cx = magI.cols / 2;
    int cy = magI.rows / 2;

    cv::Mat q0(magI, cv::Rect(0, 0, cx, cy));
    cv::Mat q1(magI, cv::Rect(cx, 0, cx, cy));
    cv::Mat q2(magI, cv::Rect(0, cy, cx, cy));
    cv::Mat q3(magI, cv::Rect(cx, cy, cx, cy));

    cv::Mat tmp;
    q0.copyTo(tmp);
    q3.copyTo(q0);
    tmp.copyTo(q3);
    q1.copyTo(tmp);
    q2.copyTo(q1);
    tmp.copyTo(q2);

    cv::normalize(magI, magI, 0, 1, cv::NORM_MINMAX);

    return magI;
}

// Perform circular shift
void circShift(const cv::Mat& in, cv::Mat& out, int dx, int dy) {
    dx = dx % in.cols;
    dy = dy % in.rows;
    if (dx < 0) dx += in.cols;
    if (dy < 0) dy += in.rows;

    cv::Mat tmp;
    // Shift x
    if (dx != 0) {
        cv::Mat part1 = in(cv::Rect(in.cols - dx, 0, dx, in.rows));
        cv::Mat part2 = in(cv::Rect(0, 0, in.cols - dx, in.rows));
        cv::hconcat(part1, part2, tmp);
    }
    else {
        tmp = in.clone();
    }

    // Shift y
    if (dy != 0) {
        cv::Mat part1 = tmp(cv::Rect(0, tmp.rows - dy, tmp.cols, dy));
        cv::Mat part2 = tmp(cv::Rect(0, 0, tmp.cols, tmp.rows - dy));
        cv::vconcat(part1, part2, out);
    }
    else {
        out = tmp.clone();
    }
}

// Blur edges of an image
cv::Mat blurEdge(const cv::Mat& img, int d = 31) {
    int h = img.rows;
    int w = img.cols;
    cv::Mat img_pad;
    cv::copyMakeBorder(img, img_pad, d, d, d, d, cv::BORDER_WRAP);
    cv::Mat img_blur;
    cv::GaussianBlur(img_pad, img_blur, cv::Size(2 * d + 1, 2 * d + 1), -1);
    img_blur = img_blur(cv::Rect(d, d, w, h)).clone();

    cv::Mat dist(h, w, CV_32F);
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            float min_dist = std::min({ static_cast<float>(x), static_cast<float>(w - x - 1),
                                        static_cast<float>(y), static_cast<float>(h - y - 1) });
            dist.at<float>(y, x) = std::min(min_dist / static_cast<float>(d), 1.0f);
        }
    }

    cv::Mat result = img.mul(dist) + img_blur.mul(1.0f - dist);
    return result;
}

// Motion blur kernel
cv::Mat motionKernel(float angle, int d, int sz = 65) {
    cv::Mat kern = cv::Mat::zeros(sz, sz, CV_32F);
    int center = sz / 2;
    float radian = angle;

    cv::Point2f pt1(center - d / 2.0f * std::cos(radian), center - d / 2.0f * std::sin(radian));
    cv::Point2f pt2(center + d / 2.0f * std::cos(radian), center + d / 2.0f * std::sin(radian));
    cv::line(kern, pt1, pt2, cv::Scalar::all(1.0f), 1, cv::LINE_AA);

    return kern;
}

// Defocus kernel
cv::Mat defocusKernel(int d, int sz = 65) {
    cv::Mat kern = cv::Mat::zeros(sz, sz, CV_32F);
    cv::circle(kern, cv::Point(sz / 2, sz / 2), d, cv::Scalar(1.0f), -1, cv::LINE_AA);
    return kern;
}

// Application state
struct AppState {
    bool defocus;
    std::atomic<float> angle_deg;
    std::atomic<int> d;
    std::atomic<int> snr_db;
    cv::Mat img;  // Original image
    cv::Mat IMG;  // DFT of blurred image
};

// FourierProcessor class - separate thread for Fourier computations
class FourierProcessor {
public:
    FourierProcessor() : stopFlag(false), updated(false) {}

    void start() {
        worker = std::thread(&FourierProcessor::processLoop, this);
    }

    void stop() {
        {
            std::lock_guard<std::mutex> lock(mtx);
            stopFlag = true;
            cv_.notify_all();
        }
        if (worker.joinable()) worker.join();
    }

    void updateImage(const cv::Mat& newImage) {
        {
            std::lock_guard<std::mutex> lock(mtx);
            image = newImage.clone();
            updated = true;
        }
        cv_.notify_one();
    }

    cv::Mat getLatestFourier() {
        std::lock_guard<std::mutex> lock(output_mtx);
        return latestFourier.clone();
    }

private:
    std::thread worker;
    bool stopFlag;
    bool updated;
    cv::Mat image;
    cv::Mat latestFourier;
    std::mutex mtx;
    std::condition_variable cv_;
    std::mutex output_mtx;

    void processLoop() {
        while (true) {
            std::unique_lock<std::mutex> lock(mtx);
            cv_.wait(lock, [this] {return updated || stopFlag; });
            if (stopFlag) break;

            cv::Mat imgToProcess = image.clone();
            updated = false;
            lock.unlock();

            // Compute fourier in separate thread
            cv::Mat fourierMag = computeDFTMagnitude(imgToProcess);

            {
                std::lock_guard<std::mutex> out_lock(output_mtx);
                latestFourier = fourierMag.clone();
            }
        }
    }
};

// ImageProcessor class
class ImageProcessor {
public:
    ImageProcessor(AppState& state, FourierProcessor& fourierProc)
        : state(state), fourierProcessor(fourierProc), stopFlag(false), updated(false) {}

    void start() {
        worker = std::thread(&ImageProcessor::processLoop, this);
    }

    void stop() {
        {
            std::lock_guard<std::mutex> lock(mtx);
            stopFlag = true;
            cv_.notify_all();
        }
        if (worker.joinable()) worker.join();
    }

    void notifyUpdate() {
        {
            std::lock_guard<std::mutex> lock(mtx);
            updated = true;
        }
        cv_.notify_one();
    }

    cv::Mat getLatestImage() {
        std::lock_guard<std::mutex> lock(output_mtx);
        return latestImage.clone();
    }

    cv::Mat getLatestKernel() {
        std::lock_guard<std::mutex> lock(kernel_mtx);
        return latestKernel.clone();
    }

    void updateState(const cv::Mat& newImg, const cv::Mat& newIMG) {
        std::lock_guard<std::mutex> lock(mtx);
        state.img = newImg;
        state.IMG = newIMG;
        updated = true;
        cv_.notify_one();
    }

private:
    AppState& state;
    FourierProcessor& fourierProcessor;
    std::thread worker;
    std::mutex mtx;
    std::condition_variable cv_;
    bool stopFlag;
    bool updated;
    std::mutex output_mtx;
    cv::Mat latestImage;
    std::mutex kernel_mtx;
    cv::Mat latestKernel;

    cv::Mat performProcessing(const AppState& state) {
        float deconv_angle_deg = state.angle_deg.load() / 2.0f;
        float angle_rad = deconv_angle_deg * CV_PI / 180.0f;
        float noise = std::pow(10.0f, -0.1f * state.snr_db.load());

        cv::Mat psf = state.defocus ? defocusKernel(state.d.load()) : motionKernel(angle_rad, state.d.load());

        {
            std::lock_guard<std::mutex> lock(kernel_mtx);
            latestKernel = psf.clone();
        }

        double psf_sum = cv::sum(psf)[0];
        if (psf_sum != 0) {
            psf /= psf_sum;
        }

        cv::Mat psf_pad = cv::Mat::zeros(state.img.size(), CV_32F);
        psf.copyTo(psf_pad(cv::Rect(0, 0, psf.cols, psf.rows)));

        cv::Mat PSF;
        cv::dft(psf_pad, PSF, cv::DFT_COMPLEX_OUTPUT);

        std::vector<cv::Mat> psf_planes(2);
        cv::split(PSF, psf_planes);
        cv::Mat denom;
        cv::magnitude(psf_planes[0], psf_planes[1], denom);
        denom = denom.mul(denom) + noise;

        cv::Mat iPSF_real = psf_planes[0] / denom;
        cv::Mat iPSF_imag = psf_planes[1] / denom;
        cv::Mat iPSF;
        cv::merge(std::vector<cv::Mat>{iPSF_real, iPSF_imag}, iPSF);

        cv::Mat RES;
        cv::mulSpectrums(state.IMG, iPSF, RES, 0);

        cv::Mat res;
        cv::idft(RES, res, cv::DFT_SCALE | cv::DFT_REAL_OUTPUT);

        cv::Mat res_shifted;
        int kh = psf.rows;
        int kw = psf.cols;
        circShift(res, res_shifted, -kw / 2, -kh / 2);

        // Now we hand off the Fourier transform computation to the separate FourierProcessor thread
        fourierProcessor.updateImage(res_shifted);

        cv::Mat res_display;
        cv::normalize(res_shifted, res_display, 0, 255, cv::NORM_MINMAX);
        res_display.convertTo(res_display, CV_8U);

        return res_display;
    }

    void processLoop() {
        while (true) {
            std::unique_lock<std::mutex> lock(mtx);
            cv_.wait(lock, [&]() { return updated || stopFlag; });

            if (stopFlag) break;

            updated = false;
            lock.unlock();

            cv::Mat processedImage = performProcessing(state);

            {
                std::lock_guard<std::mutex> out_lock(output_mtx);
                latestImage = processedImage;
            }
        }
    }
};

// Initialize SDL
bool initSDL(SDL_Window*& window, SDL_Renderer*& renderer, int& windowWidth, int& windowHeight) {
    SDL_SetHint(SDL_HINT_WINDOWS_DPI_AWARENESS, "permonitor");
    if (SDL_Init(SDL_INIT_VIDEO) != 0) {
        std::cerr << "SDL_Init Error: " << SDL_GetError() << std::endl;
        return false;
    }
    if (TTF_Init() != 0) {
        std::cerr << "TTF_Init Error: " << TTF_GetError() << std::endl;
        SDL_Quit();
        return false;
    }

    windowWidth = 1800;
    windowHeight = 800;

    window = SDL_CreateWindow("Deconvolution Controls with Images",
        SDL_WINDOWPOS_CENTERED, SDL_WINDOWPOS_CENTERED,
        windowWidth, windowHeight, SDL_WINDOW_SHOWN | SDL_WINDOW_ALLOW_HIGHDPI);
    if (!window) {
        std::cerr << "SDL_CreateWindow Error: " << SDL_GetError() << std::endl;
        TTF_Quit();
        SDL_Quit();
        return false;
    }

    renderer = SDL_CreateRenderer(window, -1,
        SDL_RENDERER_ACCELERATED | SDL_RENDERER_PRESENTVSYNC);
    if (!renderer) {
        std::cerr << "SDL_CreateRenderer Error: " << SDL_GetError() << std::endl;
        SDL_DestroyWindow(window);
        TTF_Quit();
        SDL_Quit();
        return false;
    }
    SDL_SetHint(SDL_HINT_RENDER_SCALE_QUALITY, "linear");
    return true;
}

// Cleanup SDL
void cleanupSDL(SDL_Window* window, SDL_Renderer* renderer) {
    if (font) {
        TTF_CloseFont(font);
    }
    if (renderer) {
        SDL_DestroyRenderer(renderer);
    }
    if (window) {
        SDL_DestroyWindow(window);
    }
    TTF_Quit();
    SDL_Quit();
}

// Check mouse over button
bool isMouseOverButton(int mouseX, int mouseY, const SDL_Rect& buttonRect) {
    return mouseX > buttonRect.x && mouseX < (buttonRect.x + buttonRect.w) &&
        mouseY > buttonRect.y && mouseY < (buttonRect.y + buttonRect.h);
}

int main(int argc, char** argv) {
    SDL_Window* window = nullptr;
    SDL_Renderer* renderer = nullptr;
    int windowWidth, windowHeight;
    if (!initSDL(window, renderer, windowWidth, windowHeight)) {
        return -1;
    }

    // Load font
    font = TTF_OpenFont("C:/Windows/Fonts/consola.ttf", 24);
    if (!font) {
        std::cerr << "TTF_OpenFont Error: " << TTF_GetError() << std::endl;
        cleanupSDL(window, renderer);
        return -1;
    }

    std::string initialFn = "C:/Users/Admin/Desktop/opencv_mysample/sources/samples/python/Blur_plate3.JPG";
    cv::Mat img = cv::imread(initialFn, cv::IMREAD_GRAYSCALE);
    AppState state;
    if (!img.empty()) {
        img.convertTo(img, CV_32F, 1.0 / 255.0);
        cv::Mat img_blurred = blurEdge(img);
        cv::Mat IMG;
        cv::dft(img_blurred, IMG, cv::DFT_COMPLEX_OUTPUT);

        state.defocus = false;
        state.angle_deg = 135.0f;
        state.d = 22;
        state.snr_db = 25;
        state.img = img;
        state.IMG = IMG;
    }
    else {
        state.defocus = false;
        state.angle_deg = 135.0f;
        state.d = 22;
        state.snr_db = 25;
    }

    FourierProcessor fourierProcessor;
    fourierProcessor.start();

    ImageProcessor processor(state, fourierProcessor);
    processor.start();

    // Controls
    Slider dSlider;
    dSlider.trackRect = { 50, 150, 200, 20 };
    dSlider.knobRect = { 50, 150, 20, 20 };
    dSlider.minValue = 1.0f;
    dSlider.maxValue = 50.0f;
    dSlider.currentValue = static_cast<float>(state.d.load());
    dSlider.isDragging = false;
    dSlider.label = "D Parameter";
    dSlider.initialize();

    Slider snrSlider;
    snrSlider.trackRect = { 50, 220, 200, 20 };
    snrSlider.knobRect = { 50, 220, 20, 20 };
    snrSlider.minValue = 0.0f;
    snrSlider.maxValue = 50.0f;
    snrSlider.currentValue = static_cast<float>(state.snr_db.load());
    snrSlider.isDragging = false;
    snrSlider.label = "SNR (dB)";
    snrSlider.initialize();

    RotaryKnob angleKnob(
        { 50, 300, 180, 180 },
        0.0f,
        360.0f,
        state.angle_deg.load(),
        false,
        "Angle",
        -180.0f,
        180.0f,
        95.0f,
        5
    );
    angleKnob.initialize();
    angleKnob.setCircleColor(hoverColor);

    std::atomic<float> angleValue(state.angle_deg.load());
    std::atomic<float> dValue(static_cast<float>(state.d.load()));
    std::atomic<float> snrValue(static_cast<float>(state.snr_db.load()));

    SDL_Texture* imageTexture = nullptr;
    SDL_Texture* originalImageTexture = nullptr;
    SDL_Texture* kernelTexture = nullptr;
    SDL_Texture* fourierTexture = nullptr;

    int lastAngle = -1;
    SDL_Texture* angleTextTexture = nullptr;
    SDL_Rect angleTextRect;

    int rightmost_x_controls = std::max({ dSlider.trackRect.x + dSlider.trackRect.w, snrSlider.trackRect.x + snrSlider.trackRect.w, angleKnob.trackRect.x + angleKnob.trackRect.w });

    int processed_image_x = rightmost_x_controls + 20;
    int processed_image_y = 50;
    int processed_image_w = 500;
    int processed_image_h = 500;

    int original_image_x = processed_image_x + processed_image_w + 30;
    int original_image_y = 50;
    int original_image_w = 500;
    int original_image_h = 500;

    int fourier_image_x = original_image_x + original_image_w + 30;
    int fourier_image_y = 50;
    int fourier_image_w = 500;
    int fourier_image_h = 500;

    SDL_Rect imageRect = { processed_image_x, processed_image_y, processed_image_w, processed_image_h };
    SDL_Rect originalImageRect = { original_image_x, original_image_y, original_image_w, original_image_h };
    SDL_Rect fourierImageRect = { fourier_image_x, fourier_image_y, fourier_image_w, fourier_image_h };

    bool running = true;
    SDL_Event event;

    while (running) {
        while (SDL_PollEvent(&event)) {
            switch (event.type) {
            case SDL_QUIT:
                running = false;
                break;

            case SDL_DROPFILE: {
                char* dropped_filedir = event.drop.file;
                std::string droppedPath(dropped_filedir);
                SDL_free(dropped_filedir);

                std::string extension = droppedPath.substr(droppedPath.find_last_of(".") + 1);
                std::transform(extension.begin(), extension.end(), extension.begin(), ::tolower);
                if (extension != "jpg" && extension != "jpeg" && extension != "png" && extension != "bmp") {
                    std::cerr << "Unsupported file type: " << extension << std::endl;
                    break;
                }

                cv::Mat newImg = cv::imread(droppedPath, cv::IMREAD_GRAYSCALE);
                if (newImg.empty()) {
                    std::cerr << "Failed to load dropped file: " << droppedPath << std::endl;
                    break;
                }

                newImg.convertTo(newImg, CV_32F, 1.0 / 255.0);
                cv::Mat newImg_blurred = blurEdge(newImg);
                cv::Mat newIMG;
                cv::dft(newImg_blurred, newIMG, cv::DFT_COMPLEX_OUTPUT);
                processor.updateState(newImg, newIMG);

                std::cout << "Loaded image: " << droppedPath << std::endl;
                break;
            }

            case SDL_MOUSEBUTTONDOWN:
            case SDL_MOUSEBUTTONUP:
            case SDL_MOUSEMOTION:
                dSlider.handleEvent(event, dValue);
                snrSlider.handleEvent(event, snrValue);
                angleKnob.handleEvent(event, angleValue);
                processor.notifyUpdate();
                break;

            default:
                break;
            }
        }

        state.angle_deg.store(angleValue.load());
        state.d.store(static_cast<int>(std::round(dValue.load())));
        state.snr_db.store(static_cast<int>(std::round(snrValue.load())));

        cv::Mat processedImage = processor.getLatestImage();
        if (!processedImage.empty()) {
            cv::cvtColor(processedImage, processedImage, cv::COLOR_GRAY2RGB);
            SDL_Surface* surface = SDL_CreateRGBSurfaceFrom(
                processedImage.data,
                processedImage.cols,
                processedImage.rows,
                24,
                processedImage.step,
#if SDL_BYTEORDER == SDL_BIG_ENDIAN
                0xFF0000, 0x00FF00, 0x0000FF, 0
#else
                0x0000FF, 0x00FF00, 0xFF0000, 0
#endif
            );
            if (surface) {
                if (imageTexture) SDL_DestroyTexture(imageTexture);
                imageTexture = SDL_CreateTextureFromSurface(renderer, surface);
                SDL_FreeSurface(surface);
            }
        }

        cv::Mat latestKernel = processor.getLatestKernel();
        if (!latestKernel.empty()) {
            cv::Mat kernel_display;
            cv::normalize(latestKernel, kernel_display, 0, 255, cv::NORM_MINMAX);
            kernel_display.convertTo(kernel_display, CV_8U);
            cv::Mat kernel_rgb;
            cv::cvtColor(kernel_display, kernel_rgb, cv::COLOR_GRAY2RGB);

            SDL_Surface* kernel_surface = SDL_CreateRGBSurfaceFrom(
                kernel_rgb.data,
                kernel_rgb.cols,
                kernel_rgb.rows,
                24,
                kernel_rgb.step,
#if SDL_BYTEORDER == SDL_BIG_ENDIAN
                0xFF0000, 0x00FF00, 0x0000FF, 0
#else
                0x0000FF, 0x00FF00, 0xFF0000, 0
#endif
            );
            if (kernel_surface) {
                if (kernelTexture) SDL_DestroyTexture(kernelTexture);
                kernelTexture = SDL_CreateTextureFromSurface(renderer, kernel_surface);
                SDL_FreeSurface(kernel_surface);
            }
        }

        cv::Mat latestOriginalImage = state.img.clone();
        if (!latestOriginalImage.empty()) {
            latestOriginalImage.convertTo(latestOriginalImage, CV_8U, 255.0);
            cv::cvtColor(latestOriginalImage, latestOriginalImage, cv::COLOR_GRAY2RGB);

            SDL_Surface* original_surface = SDL_CreateRGBSurfaceFrom(
                latestOriginalImage.data,
                latestOriginalImage.cols,
                latestOriginalImage.rows,
                24,
                latestOriginalImage.step,
#if SDL_BYTEORDER == SDL_BIG_ENDIAN
                0xFF0000, 0x00FF00, 0x0000FF, 0
#else
                0x0000FF, 0x00FF00, 0xFF0000, 0
#endif
            );
            if (original_surface) {
                if (originalImageTexture) SDL_DestroyTexture(originalImageTexture);
                originalImageTexture = SDL_CreateTextureFromSurface(renderer, original_surface);
                SDL_FreeSurface(original_surface);
            }
        }

        cv::Mat latestFourier = fourierProcessor.getLatestFourier();
        if (!latestFourier.empty()) {
            cv::Mat fourier_8U;
            latestFourier.convertTo(fourier_8U, CV_8U, 255.0);
            cv::Mat fourier_rgb;
            cv::cvtColor(fourier_8U, fourier_rgb, cv::COLOR_GRAY2RGB);

            SDL_Surface* fourier_surface = SDL_CreateRGBSurfaceFrom(
                fourier_rgb.data,
                fourier_rgb.cols,
                fourier_rgb.rows,
                24,
                fourier_rgb.step,
#if SDL_BYTEORDER == SDL_BIG_ENDIAN
                0xFF0000, 0x00FF00, 0x0000FF, 0
#else
                0x0000FF, 0x00FF00, 0xFF0000, 0
#endif
            );
            if (fourier_surface) {
                if (fourierTexture) SDL_DestroyTexture(fourierTexture);
                fourierTexture = SDL_CreateTextureFromSurface(renderer, fourier_surface);
                SDL_FreeSurface(fourier_surface);
            }
        }

        // Clear screen
        SDL_SetRenderDrawColor(renderer, backgroundColor.r, backgroundColor.g, backgroundColor.b, backgroundColor.a);
        SDL_RenderClear(renderer);

        // Render controls
        dSlider.currentValue = dValue.load();
        dSlider.render(renderer, font);

        snrSlider.currentValue = snrValue.load();
        snrSlider.render(renderer, font);

        angleKnob.currentValue = angleValue.load();
        angleKnob.render(renderer);

        int angleInt = static_cast<int>(std::round(angleValue.load()));
        if (angleInt != lastAngle) {
            lastAngle = angleInt;
            if (angleTextTexture) {
                SDL_DestroyTexture(angleTextTexture);
                angleTextTexture = nullptr;
            }
            std::string angleText = std::to_string(angleInt / 2) + "°";
            SDL_Surface* textSurface = TTF_RenderText_Blended(font, angleText.c_str(), textColor);
            if (textSurface) {
                angleTextTexture = SDL_CreateTextureFromSurface(renderer, textSurface);
                SDL_FreeSurface(textSurface);

                int textW = 0, textH = 0;
                SDL_QueryTexture(angleTextTexture, NULL, NULL, &textW, &textH);

                int knobCenterX = angleKnob.trackRect.x + angleKnob.trackRect.w / 2;
                int knobCenterY = angleKnob.trackRect.y + angleKnob.trackRect.h / 2;

                angleTextRect.w = textW;
                angleTextRect.h = textH;
                angleTextRect.x = knobCenterX - textW / 2;
                angleTextRect.y = knobCenterY - textH / 2;
            }
        }
        if (angleTextTexture) {
            SDL_RenderCopy(renderer, angleTextTexture, NULL, &angleTextRect);
        }

        if (kernelTexture) {
            SDL_Rect kernelRect = { 50, 600, 200, 200 };
            SDL_RenderCopy(renderer, kernelTexture, NULL, &kernelRect);
        }

        if (imageTexture) {
            SDL_RenderCopy(renderer, imageTexture, NULL, &imageRect);
        }

        if (originalImageTexture) {
            SDL_RenderCopy(renderer, originalImageTexture, NULL, &originalImageRect);
        }

        if (fourierTexture) {
            SDL_RenderCopy(renderer, fourierTexture, NULL, &fourierImageRect);
        }

        SDL_RenderPresent(renderer);
        SDL_Delay(16);
    }

    processor.stop();
    fourierProcessor.stop();

    if (imageTexture) SDL_DestroyTexture(imageTexture);
    if (originalImageTexture) SDL_DestroyTexture(originalImageTexture);
    if (kernelTexture) SDL_DestroyTexture(kernelTexture);
    if (fourierTexture) SDL_DestroyTexture(fourierTexture);
    if (angleTextTexture) SDL_DestroyTexture(angleTextTexture);

    cleanupSDL(window, renderer);

    return 0;
}
