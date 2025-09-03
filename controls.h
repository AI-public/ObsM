// controls.h
#ifndef CONTROLS_H
#define CONTROLS_H

#include <SDL.h>
#include <SDL_ttf.h>
#include <string>
#include <atomic>

// Button structure
struct Button {
    SDL_Rect rect;
    std::string label;
    bool isHovered;
    void render(SDL_Renderer* renderer, TTF_Font* font, SDL_Color buttonColor, SDL_Color hoverColor);
};

// Slider structure
struct Slider {
    SDL_Rect trackRect;
    SDL_Rect knobRect;
    float minValue;
    float maxValue;
    float currentValue;
    bool isDragging;
    std::string label;

    void render(SDL_Renderer* renderer, TTF_Font* font);
    void handleEvent(SDL_Event& event, std::atomic<float>& sliderValue);
    void initialize();
};

// RotaryKnob structure
struct RotaryKnob {
    SDL_Rect trackRect;
    float minValue;
    float maxValue;
    float currentValue;
    bool isDragging;
    std::string label;
    float minAngle;
    float maxAngle;

    float radius;   // Explicit radius for easier control
    int thickness;  // Thickness of the big circle

    SDL_Color circleColor; // New member for big circle color

    // Parameterized constructor
    RotaryKnob(SDL_Rect tr, float minV, float maxV, float currentV, bool dragging,
        std::string lbl, float minA, float maxA, float r = 0.0f, int t = 2,
        SDL_Color color = { 255, 255, 255, 255 }) // Default to white
        : trackRect(tr), minValue(minV), maxValue(maxV), currentValue(currentV),
        isDragging(dragging), label(lbl), minAngle(minA), maxAngle(maxA),
        radius(r), thickness(t), circleColor(color) {}

    void initialize();
    void handleEvent(SDL_Event& event, std::atomic<float>& knobValue);
    void setRadius(float r);    // Setter for radius
    void setThickness(int t);   // Setter for thickness
    void setCircleColor(SDL_Color color); // Setter for circle color
    void render(SDL_Renderer* renderer); // Render method

    // Getter methods for center coordinates
    int getCenterX() const { return trackRect.x + trackRect.w / 2; }
    int getCenterY() const { return trackRect.y + trackRect.h / 2; }
};

#endif // CONTROLS_H      