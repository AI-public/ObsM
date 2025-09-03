// controls.cpp
#include "controls.h"
#include <SDL.h>
#include <SDL_ttf.h>
#include <iostream>
#include <algorithm>
#include <cmath>

extern TTF_Font* font;

// -------------------- Button --------------------
void Button::render(SDL_Renderer* renderer, TTF_Font* font, SDL_Color buttonColor, SDL_Color hoverColor) {
    SDL_Color currentColor = isHovered ? hoverColor : buttonColor;
    SDL_SetRenderDrawColor(renderer, currentColor.r, currentColor.g, currentColor.b, currentColor.a);
    SDL_RenderFillRect(renderer, &rect);

    // White border
    SDL_SetRenderDrawColor(renderer, 255, 255, 255, 255);
    SDL_RenderDrawRect(renderer, &rect);

    // Render label
    SDL_Color textColor = { 255, 255, 255, 255 };
    SDL_Surface* textSurface = TTF_RenderText_Blended(font, label.c_str(), textColor);
    if (textSurface) {
        SDL_Texture* textTexture = SDL_CreateTextureFromSurface(renderer, textSurface);
        if (textTexture) {
            SDL_Rect textRect = {
                rect.x + (rect.w - textSurface->w) / 2,
                rect.y + (rect.h - textSurface->h) / 2,
                textSurface->w,
                textSurface->h
            };
            SDL_RenderCopy(renderer, textTexture, nullptr, &textRect);
            SDL_DestroyTexture(textTexture);
        }
        SDL_FreeSurface(textSurface);
    }
}

// -------------------- Slider --------------------
void Slider::initialize() {
    float t = (currentValue - minValue) / (maxValue - minValue);
    int knobX = trackRect.x + static_cast<int>(t * (trackRect.w - knobRect.w));
    knobRect.x = knobX;
}

void Slider::render(SDL_Renderer* renderer, TTF_Font* font) {
    SDL_SetRenderDrawColor(renderer, 33, 47, 93, 255);
    SDL_RenderFillRect(renderer, &trackRect);

    SDL_SetRenderDrawColor(renderer, 123, 137, 183, 255);
    SDL_RenderFillRect(renderer, &knobRect);
    SDL_SetRenderDrawColor(renderer, 255, 255, 255, 255);
    SDL_RenderDrawRect(renderer, &knobRect);

    SDL_Color textColor = { 255, 255, 255, 255 };
    SDL_Surface* textSurface = TTF_RenderText_Blended(font, label.c_str(), textColor);
    if (textSurface) {
        SDL_Texture* textTexture = SDL_CreateTextureFromSurface(renderer, textSurface);
        if (textTexture) {
            SDL_Rect textRect = {
                trackRect.x,
                trackRect.y - 45,
                textSurface->w,
                textSurface->h
            };
            SDL_RenderCopy(renderer, textTexture, nullptr, &textRect);
            SDL_DestroyTexture(textTexture);
        }
        SDL_FreeSurface(textSurface);
    }
}

void Slider::handleEvent(SDL_Event& event, std::atomic<float>& sliderValue) {
    if (event.type == SDL_MOUSEBUTTONDOWN) {
        if (event.button.button == SDL_BUTTON_LEFT) {
            int mouseX = event.button.x;
            int mouseY = event.button.y;
            SDL_Point mousePoint = { mouseX, mouseY };
            if (SDL_PointInRect(&mousePoint, &knobRect)) {
                isDragging = true;
            }
        }
    }
    else if (event.type == SDL_MOUSEBUTTONUP) {
        if (event.button.button == SDL_BUTTON_LEFT) {
            isDragging = false;
        }
    }
    else if (event.type == SDL_MOUSEMOTION && isDragging) {
        int mouseX = event.motion.x;
        int newKnobX = std::max(trackRect.x,
            std::min(mouseX - knobRect.w / 2, trackRect.x + trackRect.w - knobRect.w));
        knobRect.x = newKnobX;

        float t = static_cast<float>(knobRect.x - trackRect.x) / static_cast<float>(trackRect.w - knobRect.w);
        currentValue = minValue + t * (maxValue - minValue);
        sliderValue.store(currentValue);
    }
}

// -------------------- RotaryKnob --------------------
void RotaryKnob::initialize() {
    currentValue = std::max(std::min(currentValue, maxValue), minValue);
    isDragging = false;
    if (radius <= 0.0f) {
        radius = trackRect.w * 0.5f;
    }
}

void RotaryKnob::setRadius(float r) {
    radius = r;
}

void RotaryKnob::setThickness(int t) {
    thickness = t;
}

void RotaryKnob::setCircleColor(SDL_Color color) {
    circleColor = color;
}

void RotaryKnob::handleEvent(SDL_Event& event, std::atomic<float>& knobValue) {
    int cx = getCenterX();
    int cy = getCenterY();

    if (event.type == SDL_MOUSEBUTTONDOWN && event.button.button == SDL_BUTTON_LEFT) {
        int mouseX = event.button.x;
        int mouseY = event.button.y;
        int dx = mouseX - cx;
        int dy = mouseY - cy;
        if ((dx * dx + dy * dy) <= static_cast<int>(radius * radius)) {
            isDragging = true;
        }
    }
    else if (event.type == SDL_MOUSEBUTTONUP && event.button.button == SDL_BUTTON_LEFT) {
        isDragging = false;
    }
    else if (event.type == SDL_MOUSEMOTION && isDragging) {
        int mouseX = event.motion.x;
        int mouseY = event.motion.y;
        int dx = mouseX - cx;
        int dy = mouseY - cy;

        float angleRad = std::atan2(static_cast<float>(dy), static_cast<float>(dx));
        float angleDeg = angleRad * (180.0f / static_cast<float>(M_PI));

        if (angleDeg < minAngle) angleDeg = minAngle;
        if (angleDeg > maxAngle) angleDeg = maxAngle;

        float angleRange = maxAngle - minAngle;
        float valueRange = maxValue - minValue;
        float newT = (angleDeg - minAngle) / angleRange;
        float newValue = minValue + newT * valueRange;

        currentValue = newValue;
        knobValue.store(currentValue);
    }
}

void RotaryKnob::render(SDL_Renderer* renderer) {
    int cx = getCenterX();
    int cy = getCenterY();

    // Draw the big circle
    SDL_SetRenderDrawColor(renderer, circleColor.r, circleColor.g, circleColor.b, circleColor.a);
    double step = M_PI / 180.0 / 8.0;
    for (double angle = 0; angle < 2 * M_PI; angle += step) {
        for (int t = 0; t < thickness; t++) {
            int x = static_cast<int>(cx + (radius - t) * cos(angle));
            int y = static_cast<int>(cy + (radius - t) * sin(angle));
            SDL_RenderDrawPoint(renderer, x, y);
        }
    }

    // Calculate marker position
    float valueRange = maxValue - minValue;
    float angleRange = maxAngle - minAngle;
    float t_val = (currentValue - minValue) / valueRange;
    float currentAngleDeg = minAngle + t_val * angleRange;
    float currentAngleRad = currentAngleDeg * (static_cast<float>(M_PI) / 180.0f);

    int markerRadius = 10; // Radius set to 10 pixels
    int markerThickness = 1; // Thickness set to 2 pixels
    int markerDistance = static_cast<int>(radius - 10);
    int markerX = static_cast<int>(cx + markerDistance * cos(currentAngleRad));
    int markerY = static_cast<int>(cy + markerDistance * sin(currentAngleRad));

    // Draw the filled red inner circle
    SDL_SetRenderDrawColor(renderer, 123, 137, 183, 255); // Red color
    for (int w = -(markerRadius - markerThickness); w <= (markerRadius - markerThickness); w++) {
        for (int h = -(markerRadius - markerThickness); h <= (markerRadius - markerThickness); h++) {
            if (w * w + h * h <= (markerRadius - markerThickness) * (markerRadius - markerThickness)) {
                SDL_RenderDrawPoint(renderer, markerX + w, markerY + h);
            }
        }
    }

    // Draw the white ring
    SDL_SetRenderDrawColor(renderer, 255, 255, 255, 255); // White color
    for (int w = -markerRadius; w <= markerRadius; w++) {
        for (int h = -markerRadius; h <= markerRadius; h++) {
            int distSq = w * w + h * h;
            if (distSq <= markerRadius * markerRadius && distSq >= (markerRadius - markerThickness) * (markerRadius - markerThickness)) {
                SDL_RenderDrawPoint(renderer, markerX + w, markerY + h);
            }
        }
    }

    // Render label above the knob
    SDL_Color textColor = { 255, 255, 255, 255 };
    if (font) {
        SDL_Surface* textSurface = TTF_RenderText_Blended(font, label.c_str(), textColor);
        if (textSurface) {
            SDL_Texture* textTexture = SDL_CreateTextureFromSurface(renderer, textSurface);
            if (textTexture) {
                SDL_Rect textRect = {
                    trackRect.x,
                    trackRect.y - 45,
                    textSurface->w,
                    textSurface->h
                };
                SDL_RenderCopy(renderer, textTexture, nullptr, &textRect);
                SDL_DestroyTexture(textTexture);
            }
            SDL_FreeSurface(textSurface);
        }
    }
}
