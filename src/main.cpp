/*
 * BgCut - a tiny, offline background remover for Wayland and X11.
 *
 * SPDX-License-Identifier: MIT
 */

#include <gtk/gtk.h>

#include <opencv2/core.hpp>
#include <opencv2/dnn.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <limits>
#include <memory>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include <unistd.h>

namespace {

constexpr int kInputSize = 320;
constexpr int kCheckerSize = 14;
constexpr const char *kAppId = "org.bgcut.BgCut";
constexpr const char *kVersion = "0.1.0";

struct ImageResult {
    int width = 0;
    int height = 0;
    std::vector<guchar> original;
    std::vector<guchar> cutout;
    std::string error;
};

struct AppState {
    GtkApplication *application = nullptr;
    GtkWidget *window = nullptr;
    GtkWidget *titlebar = nullptr;
    GtkWidget *maximize_button = nullptr;
    GtkWidget *stack = nullptr;
    GtkWidget *drawing = nullptr;
    GtkWidget *spinner = nullptr;
    GtkWidget *spinner_bubble = nullptr;
    GtkWidget *status = nullptr;
    GtkWidget *save_button = nullptr;
    GtkWidget *compare_button = nullptr;
    GSimpleAction *save_action = nullptr;
    GdkPixbuf *original = nullptr;
    GdkPixbuf *cutout = nullptr;
    std::string source_path;
    std::string model_path;
    guint generation = 0;
    bool busy = false;
};

AppState app;

std::string executable_dir()
{
    char buffer[4096];
    const ssize_t length = readlink("/proc/self/exe", buffer, sizeof(buffer) - 1);
    if (length <= 0)
        return {};
    buffer[length] = '\0';
    return std::filesystem::path(buffer).parent_path().string();
}

std::string find_model()
{
    if (const char *env = g_getenv("BGCUT_MODEL"); env && *env)
        return env;

    std::vector<std::string> candidates;
    const char *data_dir = g_get_user_data_dir();
    if (data_dir)
        candidates.emplace_back(std::filesystem::path(data_dir) / "bgcut" / "u2netp.onnx");
    candidates.emplace_back("/usr/share/bgcut/u2netp.onnx");
    candidates.emplace_back("/usr/local/share/bgcut/u2netp.onnx");

    const std::string exe_dir = executable_dir();
    if (!exe_dir.empty()) {
        candidates.emplace_back(std::filesystem::path(exe_dir) / "models" / "u2netp.onnx");
        candidates.emplace_back(std::filesystem::path(exe_dir) / ".." / "models" / "u2netp.onnx");
        candidates.emplace_back(std::filesystem::path(exe_dir) / ".." / "share" / "bgcut" / "u2netp.onnx");
    }
    candidates.emplace_back("models/u2netp.onnx");

    for (const auto &candidate : candidates) {
        if (g_file_test(candidate.c_str(), G_FILE_TEST_IS_REGULAR))
            return std::filesystem::weakly_canonical(candidate).string();
    }
    return {};
}

void open_path(const std::string &path);

void set_status(const char *text)
{
    if (app.status)
        gtk_label_set_text(GTK_LABEL(app.status), text);
}

void set_busy(bool busy)
{
    app.busy = busy;
    if (app.spinner_bubble)
        gtk_widget_set_visible(app.spinner_bubble, busy);
    if (app.spinner) {
        if (busy)
            gtk_spinner_start(GTK_SPINNER(app.spinner));
        else
            gtk_spinner_stop(GTK_SPINNER(app.spinner));
    }
    if (app.save_button)
        gtk_widget_set_sensitive(app.save_button, !busy && app.cutout != nullptr);
    if (app.save_action)
        g_simple_action_set_enabled(app.save_action, !busy && app.cutout != nullptr);
    if (app.compare_button)
        gtk_widget_set_sensitive(app.compare_button, !busy && app.cutout != nullptr);
}

void show_error(const char *primary, const std::string &secondary)
{
    if (!app.window)
        return;
    GtkWidget *dialog = gtk_message_dialog_new(
        GTK_WINDOW(app.window),
        GTK_DIALOG_MODAL,
        GTK_MESSAGE_ERROR,
        GTK_BUTTONS_CLOSE,
        "%s", primary);
    gtk_message_dialog_format_secondary_text(GTK_MESSAGE_DIALOG(dialog), "%s", secondary.c_str());
    gtk_dialog_run(GTK_DIALOG(dialog));
    gtk_widget_destroy(dialog);
}

bool decode_image(const std::string &path, cv::Mat &bgr, cv::Mat &alpha, std::string &error)
{
    cv::Mat raw = cv::imread(path, cv::IMREAD_UNCHANGED);
    if (raw.empty()) {
        error = "The image could not be decoded. Try PNG, JPEG, WebP, BMP or TIFF.";
        return false;
    }

    cv::Mat image;
    if (raw.depth() == CV_16U)
        raw.convertTo(image, CV_8U, 1.0 / 257.0);
    else if (raw.depth() == CV_32F)
        raw.convertTo(image, CV_8U, 255.0);
    else if (raw.depth() != CV_8U)
        raw.convertTo(image, CV_8U);
    else
        image = raw;

    const int channels = image.channels();
    if (channels == 4) {
        cv::cvtColor(image, bgr, cv::COLOR_BGRA2BGR);
        cv::extractChannel(image, alpha, 3);
    } else if (channels == 3) {
        bgr = image;
        alpha.release();
    } else if (channels == 2) {
        std::vector<cv::Mat> planes;
        cv::split(image, planes);
        cv::cvtColor(planes[0], bgr, cv::COLOR_GRAY2BGR);
        alpha = planes[1];
    } else if (channels == 1) {
        cv::cvtColor(image, bgr, cv::COLOR_GRAY2BGR);
        alpha.release();
    } else {
        error = "Unsupported image channel layout.";
        return false;
    }
    return true;
}

bool predict_mask(const cv::Mat &bgr, const std::string &model_path, cv::Mat &mask, std::string &error)
{
    try {
        cv::dnn::Net net = cv::dnn::readNetFromONNX(model_path);
        net.setPreferableBackend(cv::dnn::DNN_BACKEND_OPENCV);

        cv::Mat rgb;
        cv::cvtColor(bgr, rgb, cv::COLOR_BGR2RGB);
        cv::Mat resized;
        cv::resize(rgb, resized, cv::Size(kInputSize, kInputSize), 0, 0, cv::INTER_AREA);

        cv::Mat scaled;
        resized.convertTo(scaled, CV_32FC3, 1.0 / 255.0);

        int sizes[] = {1, 3, kInputSize, kInputSize};
        cv::Mat blob(4, sizes, CV_32F);
        const float means[3] = {0.485f, 0.456f, 0.406f};
        const float deviations[3] = {0.229f, 0.224f, 0.225f};
        for (int c = 0; c < 3; ++c) {
            for (int y = 0; y < kInputSize; ++y) {
                const cv::Vec3f *row = scaled.ptr<cv::Vec3f>(y);
                float *dst = blob.ptr<float>(0, c, y);
                for (int x = 0; x < kInputSize; ++x)
                    dst[x] = (row[x][c] - means[c]) / deviations[c];
            }
        }

        net.setInput(blob);
        std::vector<cv::Mat> outputs;
        net.forward(outputs, net.getUnconnectedOutLayersNames());
        if (outputs.empty() || outputs[0].total() != static_cast<size_t>(kInputSize * kInputSize)) {
            error = "The background-removal model returned an unexpected result.";
            return false;
        }

        cv::Mat prediction = outputs[0].clone();
        const float *values = prediction.ptr<float>();
        float low = std::numeric_limits<float>::max();
        float high = std::numeric_limits<float>::lowest();
        const size_t count = static_cast<size_t>(kInputSize) * kInputSize;
        for (size_t i = 0; i < count; ++i) {
            low = std::min(low, values[i]);
            high = std::max(high, values[i]);
        }
        const float range = high - low;
        if (!(range > 0.0f)) {
            error = "The background-removal model produced an empty mask.";
            return false;
        }

        cv::Mat small_mask(kInputSize, kInputSize, CV_32F);
        float *mask_values = small_mask.ptr<float>();
        for (size_t i = 0; i < count; ++i)
            mask_values[i] = (values[i] - low) / range;

        cv::resize(small_mask, mask, bgr.size(), 0, 0, cv::INTER_LINEAR);
        return true;
    } catch (const cv::Exception &exception) {
        error = exception.what();
        return false;
    } catch (const std::exception &exception) {
        error = exception.what();
        return false;
    }
}

std::vector<guchar> make_rgba(const cv::Mat &bgr, const cv::Mat &alpha, const cv::Mat *mask)
{
    const int width = bgr.cols;
    const int height = bgr.rows;
    std::vector<guchar> rgba(static_cast<size_t>(width) * height * 4);

    const bool has_alpha = !alpha.empty();
    for (int y = 0; y < height; ++y) {
        const uchar *source = bgr.ptr<uchar>(y);
        const uchar *alpha_row = has_alpha ? alpha.ptr<uchar>(y) : nullptr;
        const float *mask_row = mask ? mask->ptr<float>(y) : nullptr;
        guchar *destination = rgba.data() + static_cast<size_t>(y) * width * 4;
        for (int x = 0; x < width; ++x) {
            float value = 255.0f;
            if (mask_row)
                value = std::clamp(mask_row[x], 0.0f, 1.0f) * 255.0f;
            if (alpha_row)
                value *= alpha_row[x] / 255.0f;
            destination[x * 4 + 0] = source[x * 3 + 2];
            destination[x * 4 + 1] = source[x * 3 + 1];
            destination[x * 4 + 2] = source[x * 3 + 0];
            destination[x * 4 + 3] = static_cast<guchar>(std::lround(std::clamp(value, 0.0f, 255.0f)));
        }
    }
    return rgba;
}

GdkPixbuf *pixbuf_from_rgba(const std::vector<guchar> &pixels, int width, int height)
{
    GdkPixbuf *pixbuf = gdk_pixbuf_new(GDK_COLORSPACE_RGB, TRUE, 8, width, height);
    if (!pixbuf)
        return nullptr;
    const int destination_stride = gdk_pixbuf_get_rowstride(pixbuf);
    guchar *destination = gdk_pixbuf_get_pixels(pixbuf);
    const size_t source_stride = static_cast<size_t>(width) * 4;
    for (int y = 0; y < height; ++y)
        std::memcpy(destination + static_cast<size_t>(y) * destination_stride,
                    pixels.data() + static_cast<size_t>(y) * source_stride,
                    source_stride);
    return pixbuf;
}

void choose_image()
{
    if (!app.window)
        return;

    GtkFileChooserNative *dialog = gtk_file_chooser_native_new(
        "Open Image", GTK_WINDOW(app.window), GTK_FILE_CHOOSER_ACTION_OPEN,
        "_Open", "_Cancel");
    gtk_native_dialog_set_modal(GTK_NATIVE_DIALOG(dialog), TRUE);

    GtkFileFilter *filter = gtk_file_filter_new();
    gtk_file_filter_set_name(filter, "Images");
    gtk_file_filter_add_pattern(filter, "*.png");
    gtk_file_filter_add_pattern(filter, "*.jpg");
    gtk_file_filter_add_pattern(filter, "*.jpeg");
    gtk_file_filter_add_pattern(filter, "*.webp");
    gtk_file_filter_add_pattern(filter, "*.bmp");
    gtk_file_filter_add_pattern(filter, "*.tif");
    gtk_file_filter_add_pattern(filter, "*.tiff");
    GtkFileFilter *all = gtk_file_filter_new();
    gtk_file_filter_set_name(all, "All files");
    gtk_file_filter_add_pattern(all, "*");
    gtk_file_chooser_add_filter(GTK_FILE_CHOOSER(dialog), filter);
    gtk_file_chooser_add_filter(GTK_FILE_CHOOSER(dialog), all);

    g_signal_connect(dialog, "response", G_CALLBACK(+[](GtkNativeDialog *native, gint response, gpointer) {
        if (response == GTK_RESPONSE_ACCEPT) {
            char *filename = gtk_file_chooser_get_filename(GTK_FILE_CHOOSER(native));
            if (filename) {
                std::string path(filename);
                g_free(filename);
                open_path(path);
            }
        }
        g_object_unref(native);
    }), nullptr);

    gtk_native_dialog_show(GTK_NATIVE_DIALOG(dialog));
}

std::string output_name()
{
    std::filesystem::path path(app.source_path);
    std::string stem = path.stem().string();
    if (stem.empty())
        stem = "image";
    return stem + "-no-bg.png";
}

void save_cutout()
{
    if (!app.window || !app.cutout || app.busy)
        return;

    GtkFileChooserNative *dialog = gtk_file_chooser_native_new(
        "Save Transparent PNG", GTK_WINDOW(app.window), GTK_FILE_CHOOSER_ACTION_SAVE,
        "_Save", "_Cancel");
    gtk_native_dialog_set_modal(GTK_NATIVE_DIALOG(dialog), TRUE);
    GtkFileChooser *chooser = GTK_FILE_CHOOSER(dialog);
    gtk_file_chooser_set_do_overwrite_confirmation(chooser, TRUE);
    gtk_file_chooser_set_current_name(chooser, output_name().c_str());

    if (!app.source_path.empty()) {
        std::filesystem::path parent = std::filesystem::path(app.source_path).parent_path();
        if (!parent.empty())
            gtk_file_chooser_set_current_folder(chooser, parent.string().c_str());
    }

    GtkFileFilter *filter = gtk_file_filter_new();
    gtk_file_filter_set_name(filter, "PNG image");
    gtk_file_filter_add_pattern(filter, "*.png");
    gtk_file_chooser_add_filter(chooser, filter);

    g_signal_connect(dialog, "response", G_CALLBACK(+[](GtkNativeDialog *native, gint response, gpointer) {
        if (response == GTK_RESPONSE_ACCEPT) {
            char *filename = gtk_file_chooser_get_filename(GTK_FILE_CHOOSER(native));
            if (filename && app.cutout) {
                std::string path(filename);
                g_free(filename);
                if (path.size() < 4 || g_ascii_strcasecmp(path.c_str() + path.size() - 4, ".png") != 0)
                    path += ".png";
                GError *error = nullptr;
                if (gdk_pixbuf_save(app.cutout, path.c_str(), "png", &error, nullptr)) {
                    const std::string message = "Saved " + std::filesystem::path(path).filename().string();
                    set_status(message.c_str());
                } else {
                    std::string detail = error ? error->message : "Unknown save error.";
                    if (error)
                        g_error_free(error);
                    show_error("Could not save the image", detail);
                }
            }
        }
        g_object_unref(native);
    }), nullptr);

    gtk_native_dialog_show(GTK_NATIVE_DIALOG(dialog));
}

void open_path(const std::string &path)
{
    if (!app.window)
        return;

    if (app.model_path.empty())
        app.model_path = find_model();
    if (app.model_path.empty()) {
        show_error("Background-removal model not found",
                   "Install the package so /usr/share/bgcut/u2netp.onnx exists, "
                   "or set BGCUT_MODEL to a U²-Netp ONNX file.");
        return;
    }

    const guint generation = ++app.generation;
    const std::string previous_source = app.source_path;
    app.source_path = path;
    set_status("Removing background…");
    set_busy(true);

    const std::string model_path = app.model_path;
    std::thread([generation, path, model_path, previous_source]() {
        auto result = std::make_shared<ImageResult>();
        try {
            cv::Mat bgr;
            cv::Mat alpha;
            cv::Mat mask;

            if (!decode_image(path, bgr, alpha, result->error)) {
                // handled below
            } else if (!predict_mask(bgr, model_path, mask, result->error)) {
                // handled below
            } else {
                result->width = bgr.cols;
                result->height = bgr.rows;
                result->original = make_rgba(bgr, alpha, nullptr);
                result->cutout = make_rgba(bgr, alpha, &mask);
            }
        } catch (const std::exception &exception) {
            result->error = exception.what();
        } catch (...) {
            result->error = "Unexpected error while processing the image.";
        }

        struct Completed {
            guint generation;
            std::shared_ptr<ImageResult> result;
            std::string previous_source;
        };
        auto *completed = new Completed{generation, std::move(result), previous_source};
        g_idle_add_full(G_PRIORITY_DEFAULT_IDLE, +[](gpointer data) -> gboolean {
            std::unique_ptr<Completed> completed(static_cast<Completed *>(data));
            if (completed->generation != app.generation)
                return G_SOURCE_REMOVE;

            set_busy(false);
            if (!completed->result->error.empty()) {
                app.source_path = completed->previous_source;
                set_status("Could not remove the background.");
                show_error("Could not remove the background", completed->result->error);
                return G_SOURCE_REMOVE;
            }

            GdkPixbuf *original = pixbuf_from_rgba(completed->result->original,
                                                   completed->result->width,
                                                   completed->result->height);
            GdkPixbuf *cutout = pixbuf_from_rgba(completed->result->cutout,
                                                 completed->result->width,
                                                 completed->result->height);
            if (!original || !cutout) {
                if (original)
                    g_object_unref(original);
                if (cutout)
                    g_object_unref(cutout);
                set_status("Could not display the result.");
                return G_SOURCE_REMOVE;
            }

            if (app.original)
                g_object_unref(app.original);
            if (app.cutout)
                g_object_unref(app.cutout);
            app.original = original;
            app.cutout = cutout;

            gtk_toggle_button_set_active(GTK_TOGGLE_BUTTON(app.compare_button), FALSE);
            gtk_stack_set_visible_child_name(GTK_STACK(app.stack), "preview");
            gtk_widget_queue_draw(app.drawing);
            set_busy(false);
            set_status("Background removed. Press Save for a transparent PNG.");
            return G_SOURCE_REMOVE;
        }, completed, nullptr);
    }).detach();
}

void draw_checkerboard(cairo_t *cr, double x, double y, double width, double height)
{
    cairo_save(cr);
    cairo_rectangle(cr, x, y, width, height);
    cairo_clip(cr);
    cairo_set_source_rgb(cr, 0.88, 0.88, 0.88);
    cairo_paint(cr);
    cairo_set_source_rgb(cr, 0.96, 0.96, 0.96);
    const int columns = static_cast<int>(std::ceil(width / kCheckerSize));
    const int rows = static_cast<int>(std::ceil(height / kCheckerSize));
    for (int row = 0; row < rows; ++row) {
        for (int column = row % 2; column < columns; column += 2) {
            cairo_rectangle(cr,
                            x + column * kCheckerSize,
                            y + row * kCheckerSize,
                            kCheckerSize, kCheckerSize);
        }
    }
    cairo_fill(cr);
    cairo_restore(cr);
}

gboolean on_draw(GtkWidget *widget, cairo_t *cr, gpointer)
{
    GtkAllocation allocation;
    gtk_widget_get_allocation(widget, &allocation);

    GdkPixbuf *pixbuf = app.cutout;
    if (app.compare_button && gtk_toggle_button_get_active(GTK_TOGGLE_BUTTON(app.compare_button)))
        pixbuf = app.original;
    if (!pixbuf)
        return FALSE;

    const int image_width = gdk_pixbuf_get_width(pixbuf);
    const int image_height = gdk_pixbuf_get_height(pixbuf);
    if (image_width <= 0 || image_height <= 0)
        return FALSE;

    const double margin = 24.0;
    const double available_width = std::max(1.0, allocation.width - margin * 2);
    const double available_height = std::max(1.0, allocation.height - margin * 2);
    const double scale = std::min(available_width / image_width, available_height / image_height);
    const double draw_width = image_width * scale;
    const double draw_height = image_height * scale;
    const double x = (allocation.width - draw_width) / 2.0;
    const double y = (allocation.height - draw_height) / 2.0;

    cairo_save(cr);
    cairo_rectangle(cr, x, y, draw_width, draw_height);
    cairo_clip(cr);
    draw_checkerboard(cr, x, y, draw_width, draw_height);
    cairo_translate(cr, x, y);
    cairo_scale(cr, scale, scale);
    gdk_cairo_set_source_pixbuf(cr, pixbuf, 0, 0);
    cairo_pattern_set_filter(cairo_get_source(cr), CAIRO_FILTER_BEST);
    cairo_paint(cr);
    cairo_restore(cr);

    cairo_save(cr);
    cairo_rectangle(cr, x + 0.5, y + 0.5, draw_width - 1, draw_height - 1);
    cairo_set_source_rgba(cr, 0, 0, 0, 0.18);
    cairo_set_line_width(cr, 1);
    cairo_stroke(cr);
    cairo_restore(cr);
    return TRUE;
}

void on_compare_toggled(GtkToggleButton *, gpointer)
{
    if (app.drawing)
        gtk_widget_queue_draw(app.drawing);
}

GtkWidget *build_empty_page()
{
    GtkWidget *box = gtk_box_new(GTK_ORIENTATION_VERTICAL, 10);
    gtk_widget_set_halign(box, GTK_ALIGN_CENTER);
    gtk_widget_set_valign(box, GTK_ALIGN_CENTER);

    GtkWidget *icon = gtk_image_new_from_icon_name("image-x-generic-symbolic", GTK_ICON_SIZE_DIALOG);
    gtk_image_set_pixel_size(GTK_IMAGE(icon), 72);
    gtk_widget_set_opacity(icon, 0.45);
    gtk_box_pack_start(GTK_BOX(box), icon, FALSE, FALSE, 0);

    GtkWidget *title = gtk_label_new(nullptr);
    gtk_label_set_markup(GTK_LABEL(title), "<span size='x-large' weight='bold'>Drop an image here</span>");
    gtk_box_pack_start(GTK_BOX(box), title, FALSE, FALSE, 0);

    GtkWidget *hint = gtk_label_new("or press Open · backgrounds are removed automatically");
    gtk_style_context_add_class(gtk_widget_get_style_context(hint), "dim-label");
    gtk_box_pack_start(GTK_BOX(box), hint, FALSE, FALSE, 0);
    return box;
}


void show_about()
{
    if (!app.window)
        return;
    gtk_show_about_dialog(GTK_WINDOW(app.window),
                          "program-name", "BgCut",
                          "version", kVersion,
                          "comments", "Locally removes image backgrounds with the U²-Netp model.\n"
                                      "No uploads, accounts or telemetry.",
                          "license-type", GTK_LICENSE_MIT_X11,
                          "logo-icon-name", kAppId,
                          "title", "About BgCut",
                          nullptr);
}

void on_open_clicked(GtkButton *, gpointer)
{
    choose_image();
}

void on_save_clicked(GtkButton *, gpointer)
{
    save_cutout();
}

void on_about_clicked(GtkWidget *, gpointer)
{
    show_about();
}

void on_quit_clicked(GtkWidget *, gpointer)
{
    if (app.window)
        gtk_widget_destroy(app.window);
}

void on_window_destroy(GtkWidget *, gpointer)
{
    app.window = nullptr;
    app.generation++;
    if (app.original) {
        g_object_unref(app.original);
        app.original = nullptr;
    }
    if (app.cutout) {
        g_object_unref(app.cutout);
        app.cutout = nullptr;
    }
}

void update_maximize_icon()
{
    if (!app.maximize_button || !app.window)
        return;
    const bool maximized = gtk_window_is_maximized(GTK_WINDOW(app.window));
    gtk_button_set_image(GTK_BUTTON(app.maximize_button),
                         gtk_image_new_from_icon_name(maximized ? "window-restore"
                                                                : "window-maximize",
                                                      GTK_ICON_SIZE_MENU));
    gtk_widget_set_tooltip_text(app.maximize_button,
                                maximized ? "Restore" : "Maximize");
}

void toggle_maximize()
{
    if (!app.window)
        return;
    if (gtk_window_is_maximized(GTK_WINDOW(app.window)))
        gtk_window_unmaximize(GTK_WINDOW(app.window));
    else
        gtk_window_maximize(GTK_WINDOW(app.window));
}

void on_minimize_clicked(GtkButton *, gpointer)
{
    if (app.window)
        gtk_window_iconify(GTK_WINDOW(app.window));
}

void on_maximize_clicked(GtkButton *, gpointer)
{
    toggle_maximize();
}

void on_close_clicked(GtkButton *, gpointer)
{
    if (app.window)
        gtk_window_close(GTK_WINDOW(app.window));
}

gboolean on_titlebar_press(GtkWidget *, GdkEventButton *event, gpointer)
{
    if (event->button != GDK_BUTTON_PRIMARY)
        return FALSE;

    if (event->type == GDK_2BUTTON_PRESS) {
        toggle_maximize();
        return TRUE;
    }
    if (event->type == GDK_BUTTON_PRESS) {
        GtkWidget *event_widget = gtk_get_event_widget(reinterpret_cast<GdkEvent *>(event));
        if (event_widget && GTK_IS_BUTTON(event_widget))
            return FALSE;
        GdkWindow *window = gtk_widget_get_window(app.window);
        if (window) {
            gtk_window_begin_move_drag(GTK_WINDOW(app.window), event->button,
                                       static_cast<gint>(event->x_root),
                                       static_cast<gint>(event->y_root), event->time);
            return TRUE;
        }
    }
    return FALSE;
}

gboolean on_window_state_event(GtkWidget *, GdkEventWindowState *event, gpointer)
{
    if (event->changed_mask & GDK_WINDOW_STATE_MAXIMIZED)
        update_maximize_icon();
    return FALSE;
}

GtkWidget *make_title_button(const char *icon, const char *style_class, GCallback callback)
{
    GtkWidget *button = gtk_button_new_from_icon_name(icon, GTK_ICON_SIZE_MENU);
    gtk_widget_set_size_request(button, 24, 24);
    gtk_widget_set_focus_on_click(button, FALSE);
    GtkStyleContext *style = gtk_widget_get_style_context(button);
    gtk_style_context_add_class(style, "titlebutton");
    gtk_style_context_add_class(style, style_class);
    g_signal_connect(button, "clicked", callback, nullptr);
    return button;
}

GtkWidget *build_titlebar()
{
    GtkWidget *titlebar = gtk_box_new(GTK_ORIENTATION_HORIZONTAL, 0);
    gtk_widget_set_size_request(titlebar, -1, 30);
    gtk_style_context_add_class(gtk_widget_get_style_context(titlebar), "bgcut-titlebar");
    gtk_widget_add_events(titlebar, GDK_BUTTON_PRESS_MASK);
    g_signal_connect(titlebar, "button-press-event", G_CALLBACK(on_titlebar_press), nullptr);

    GtkWidget *center = gtk_overlay_new();
    gtk_widget_set_hexpand(center, TRUE);
    gtk_widget_set_vexpand(center, TRUE);
    gtk_container_add(GTK_CONTAINER(titlebar), center);

    GtkWidget *bar = gtk_box_new(GTK_ORIENTATION_HORIZONTAL, 6);
    gtk_widget_set_hexpand(bar, TRUE);
    gtk_widget_set_vexpand(bar, TRUE);
    gtk_widget_add_events(bar, GDK_BUTTON_PRESS_MASK);
    g_signal_connect(bar, "button-press-event", G_CALLBACK(on_titlebar_press), nullptr);
    gtk_container_add(GTK_CONTAINER(center), bar);

    GtkWidget *left = gtk_box_new(GTK_ORIENTATION_HORIZONTAL, 4);
    GtkIconTheme *icon_theme = gtk_icon_theme_get_default();
    const char *app_icon = gtk_icon_theme_has_icon(icon_theme, kAppId) ? kAppId
                                                                       : "image-x-generic-symbolic";
    GtkWidget *icon = gtk_image_new_from_icon_name(app_icon, GTK_ICON_SIZE_MENU);
    gtk_image_set_pixel_size(GTK_IMAGE(icon), 16);
    gtk_box_pack_start(GTK_BOX(left), icon, FALSE, FALSE, 0);

    GtkWidget *open_button = gtk_button_new_with_label("Open");
    gtk_widget_set_tooltip_text(open_button, "Open an image (Ctrl+O)");
    gtk_widget_set_focus_on_click(open_button, FALSE);
    g_signal_connect(open_button, "clicked", G_CALLBACK(on_open_clicked), nullptr);
    gtk_box_pack_start(GTK_BOX(left), open_button, FALSE, FALSE, 0);
    gtk_box_pack_start(GTK_BOX(bar), left, FALSE, FALSE, 0);

    GtkWidget *right = gtk_box_new(GTK_ORIENTATION_HORIZONTAL, 4);

    GtkWidget *menu_button = gtk_menu_button_new();
    gtk_widget_set_focus_on_click(menu_button, FALSE);
    gtk_button_set_image(GTK_BUTTON(menu_button),
                         gtk_image_new_from_icon_name("open-menu-symbolic", GTK_ICON_SIZE_MENU));
    GtkWidget *popover = gtk_popover_new(nullptr);
    GtkWidget *menu_box = gtk_box_new(GTK_ORIENTATION_VERTICAL, 2);
    gtk_container_set_border_width(GTK_CONTAINER(menu_box), 6);

    GtkWidget *about = gtk_model_button_new();
    g_object_set(about, "text", "About BgCut", nullptr);
    g_signal_connect(about, "clicked", G_CALLBACK(on_about_clicked), nullptr);
    gtk_box_pack_start(GTK_BOX(menu_box), about, FALSE, FALSE, 0);

    GtkWidget *quit = gtk_model_button_new();
    g_object_set(quit, "text", "Quit", nullptr);
    g_signal_connect(quit, "clicked", G_CALLBACK(on_quit_clicked), nullptr);
    gtk_box_pack_start(GTK_BOX(menu_box), quit, FALSE, FALSE, 0);

    gtk_container_add(GTK_CONTAINER(popover), menu_box);
    gtk_widget_show_all(menu_box);
    gtk_menu_button_set_popover(GTK_MENU_BUTTON(menu_button), popover);

    app.save_button = gtk_button_new_with_label("Save");
    gtk_widget_set_tooltip_text(app.save_button, "Save a transparent PNG (Ctrl+S)");
    gtk_style_context_add_class(gtk_widget_get_style_context(app.save_button), "suggested-action");
    gtk_widget_set_sensitive(app.save_button, FALSE);
    gtk_widget_set_focus_on_click(app.save_button, FALSE);
    g_signal_connect(app.save_button, "clicked", G_CALLBACK(on_save_clicked), nullptr);
    gtk_box_pack_start(GTK_BOX(right), app.save_button, FALSE, FALSE, 0);

    app.compare_button = gtk_toggle_button_new_with_label("Original");
    gtk_widget_set_tooltip_text(app.compare_button, "Compare with the original (Space)");
    gtk_widget_set_sensitive(app.compare_button, FALSE);
    gtk_widget_set_focus_on_click(app.compare_button, FALSE);
    g_signal_connect(app.compare_button, "toggled", G_CALLBACK(on_compare_toggled), nullptr);
    gtk_box_pack_start(GTK_BOX(right), app.compare_button, FALSE, FALSE, 0);

    gtk_box_pack_start(GTK_BOX(right), menu_button, FALSE, FALSE, 0);

    app.maximize_button = make_title_button("window-maximize", "maximize",
                                            G_CALLBACK(on_maximize_clicked));
    gtk_box_pack_start(GTK_BOX(right),
                       make_title_button("window-minimize", "minimize",
                                         G_CALLBACK(on_minimize_clicked)),
                       FALSE, FALSE, 0);
    gtk_box_pack_start(GTK_BOX(right), app.maximize_button, FALSE, FALSE, 0);
    gtk_box_pack_start(GTK_BOX(right),
                       make_title_button("window-close", "close",
                                         G_CALLBACK(on_close_clicked)),
                       FALSE, FALSE, 0);

    gtk_box_pack_end(GTK_BOX(bar), right, FALSE, FALSE, 0);

    GtkWidget *title = gtk_label_new("BgCut");
    gtk_style_context_add_class(gtk_widget_get_style_context(title), "title");
    gtk_widget_set_halign(title, GTK_ALIGN_CENTER);
    gtk_widget_set_valign(title, GTK_ALIGN_CENTER);
    gtk_widget_set_can_focus(title, FALSE);
    gtk_overlay_add_overlay(GTK_OVERLAY(center), title);

    return titlebar;
}

void on_drag_data_received(GtkWidget *, GdkDragContext *context, gint, gint,
                           GtkSelectionData *selection, guint, guint timestamp, gpointer)
{
    gchar **uris = gtk_selection_data_get_uris(selection);
    bool accepted = false;
    if (uris) {
        for (int i = 0; uris[i] && !accepted; ++i) {
            gchar *filename = g_filename_from_uri(uris[i], nullptr, nullptr);
            if (filename) {
                if (g_file_test(filename, G_FILE_TEST_IS_REGULAR)) {
                    open_path(filename);
                    accepted = true;
                }
                g_free(filename);
            }
        }
        g_strfreev(uris);
    }
    gtk_drag_finish(context, accepted, FALSE, timestamp);
}

void setup_actions()
{
    GSimpleAction *open_action = g_simple_action_new("open", nullptr);
    g_signal_connect(open_action, "activate", G_CALLBACK(+[](GSimpleAction *, GVariant *, gpointer) { choose_image(); }), nullptr);
    g_action_map_add_action(G_ACTION_MAP(app.window), G_ACTION(open_action));
    g_object_unref(open_action);

    app.save_action = g_simple_action_new("save", nullptr);
    g_simple_action_set_enabled(app.save_action, FALSE);
    g_signal_connect(app.save_action, "activate", G_CALLBACK(+[](GSimpleAction *, GVariant *, gpointer) { save_cutout(); }), nullptr);
    g_action_map_add_action(G_ACTION_MAP(app.window), G_ACTION(app.save_action));

    GSimpleAction *compare_action = g_simple_action_new("compare", nullptr);
    g_signal_connect(compare_action, "activate", G_CALLBACK(+[](GSimpleAction *, GVariant *, gpointer) {
        if (app.compare_button && gtk_widget_is_sensitive(app.compare_button))
            gtk_toggle_button_set_active(GTK_TOGGLE_BUTTON(app.compare_button),
                                         !gtk_toggle_button_get_active(GTK_TOGGLE_BUTTON(app.compare_button)));
    }), nullptr);
    g_action_map_add_action(G_ACTION_MAP(app.window), G_ACTION(compare_action));
    g_object_unref(compare_action);

    GSimpleAction *about_action = g_simple_action_new("about", nullptr);
    g_signal_connect(about_action, "activate", G_CALLBACK(+[](GSimpleAction *, GVariant *, gpointer) { show_about(); }), nullptr);
    g_action_map_add_action(G_ACTION_MAP(app.window), G_ACTION(about_action));
    g_object_unref(about_action);

    GSimpleAction *quit_action = g_simple_action_new("quit", nullptr);
    g_signal_connect(quit_action, "activate", G_CALLBACK(+[](GSimpleAction *, GVariant *, gpointer) {
        if (app.window)
            gtk_widget_destroy(app.window);
    }), nullptr);
    g_action_map_add_action(G_ACTION_MAP(app.window), G_ACTION(quit_action));
    g_object_unref(quit_action);

    const char *open_accels[] = {"<Primary>o", nullptr};
    const char *save_accels[] = {"<Primary>s", nullptr};
    const char *compare_accels[] = {"space", nullptr};
    const char *quit_accels[] = {"<Primary>q", nullptr};
    gtk_application_set_accels_for_action(app.application, "win.open", open_accels);
    gtk_application_set_accels_for_action(app.application, "win.save", save_accels);
    gtk_application_set_accels_for_action(app.application, "win.compare", compare_accels);
    gtk_application_set_accels_for_action(app.application, "win.quit", quit_accels);
}

struct ThemePalette {
    GdkRGBA window_bg;
    GdkRGBA window_fg;
    GdkRGBA view_bg;
    GdkRGBA button_bg;
    GdkRGBA header_bg;
    GdkRGBA header_fg;
    GdkRGBA header_inactive_bg;
    GdkRGBA header_inactive_fg;
    GdkRGBA selection_bg;
    GdkRGBA selection_fg;
    GdkRGBA accent;
    GdkRGBA tooltip_bg;
    GdkRGBA tooltip_fg;
    GdkRGBA inactive_fg;
    std::string font_family;
    int font_size = 0;
    bool valid = false;
    bool dark = true;
};

GdkRGBA rgba(double red, double green, double blue, double alpha = 1.0)
{
    GdkRGBA color;
    color.red = red;
    color.green = green;
    color.blue = blue;
    color.alpha = alpha;
    return color;
}

double luminance(const GdkRGBA &color)
{
    return 0.2126 * color.red + 0.7152 * color.green + 0.0722 * color.blue;
}

GdkRGBA blend(const GdkRGBA &first, const GdkRGBA &second, double amount)
{
    GdkRGBA result;
    result.red = first.red + (second.red - first.red) * amount;
    result.green = first.green + (second.green - first.green) * amount;
    result.blue = first.blue + (second.blue - first.blue) * amount;
    result.alpha = first.alpha + (second.alpha - first.alpha) * amount;
    return result;
}

bool read_color(GKeyFile *file, const char *group, const char *key, GdkRGBA &color)
{
    gchar *value = g_key_file_get_string(file, group, key, nullptr);
    if (!value)
        return false;

    int red = 0;
    int green = 0;
    int blue = 0;
    bool parsed = false;
    if (std::sscanf(value, "%d,%d,%d", &red, &green, &blue) == 3) {
        color = rgba(std::clamp(red, 0, 255) / 255.0,
                     std::clamp(green, 0, 255) / 255.0,
                     std::clamp(blue, 0, 255) / 255.0);
        parsed = true;
    } else if (gdk_rgba_parse(&color, value)) {
        parsed = true;
    }

    g_free(value);
    return parsed;
}

GdkRGBA color_or(GKeyFile *file, const char *group, const char *key, const GdkRGBA &fallback)
{
    GdkRGBA color;
    return read_color(file, group, key, color) ? color : fallback;
}

std::string css_color(const GdkRGBA &color)
{
    char buffer[32];
    std::snprintf(buffer, sizeof(buffer), "#%02x%02x%02x",
                  static_cast<int>(std::lround(std::clamp(color.red, 0.0, 1.0) * 255.0)),
                  static_cast<int>(std::lround(std::clamp(color.green, 0.0, 1.0) * 255.0)),
                  static_cast<int>(std::lround(std::clamp(color.blue, 0.0, 1.0) * 255.0)));
    return buffer;
}

std::string css_rgba(const GdkRGBA &color, double alpha)
{
    char buffer[80];
    std::snprintf(buffer, sizeof(buffer), "rgba(%d, %d, %d, %.3f)",
                  static_cast<int>(std::lround(std::clamp(color.red, 0.0, 1.0) * 255.0)),
                  static_cast<int>(std::lround(std::clamp(color.green, 0.0, 1.0) * 255.0)),
                  static_cast<int>(std::lround(std::clamp(color.blue, 0.0, 1.0) * 255.0)),
                  alpha);
    return buffer;
}

bool load_qt_palette(ThemePalette &theme)
{
    const char *theme_mode = g_getenv("BGCUT_THEME");
    if (theme_mode && g_ascii_strcasecmp(theme_mode, "none") == 0)
        return false;

    std::string config_path;
    if (const char *custom = g_getenv("BGCUT_THEME_FILE"); custom && *custom) {
        config_path = custom;
    } else {
        config_path = std::filesystem::path(g_get_user_config_dir()) / "kdeglobals";
    }

    GKeyFile *file = g_key_file_new();
    if (!g_key_file_load_from_file(file, config_path.c_str(), G_KEY_FILE_NONE, nullptr)) {
        g_key_file_free(file);
        return false;
    }

    const GdkRGBA fallback_window_bg = rgba(0.16, 0.18, 0.22);
    const GdkRGBA fallback_window_fg = rgba(0.98, 0.99, 1.0);
    const GdkRGBA fallback_view_bg = rgba(0.10, 0.12, 0.15);
    const GdkRGBA fallback_button_bg = rgba(0.18, 0.21, 0.25);
    const GdkRGBA fallback_selection_bg = rgba(0.27, 0.35, 0.53);
    const GdkRGBA fallback_selection_fg = rgba(1.0, 1.0, 1.0);
    const GdkRGBA fallback_inactive = rgba(0.62, 0.66, 0.72);

    theme.window_bg = color_or(file, "Colors:Window", "BackgroundNormal", fallback_window_bg);
    theme.window_fg = color_or(file, "Colors:Window", "ForegroundNormal", fallback_window_fg);
    theme.view_bg = color_or(file, "Colors:View", "BackgroundNormal", fallback_view_bg);
    theme.button_bg = color_or(file, "Colors:Button", "BackgroundNormal", fallback_button_bg);
    theme.selection_bg = color_or(file, "Colors:Selection", "BackgroundNormal", fallback_selection_bg);
    theme.selection_fg = color_or(file, "Colors:Selection", "ForegroundNormal", fallback_selection_fg);
    theme.inactive_fg = color_or(file, "Colors:Window", "ForegroundInactive", fallback_inactive);
    theme.tooltip_bg = color_or(file, "Colors:Tooltip", "BackgroundNormal", theme.window_bg);
    theme.tooltip_fg = color_or(file, "Colors:Tooltip", "ForegroundNormal", theme.window_fg);
    theme.accent = color_or(file, "General", "AccentColor", theme.selection_bg);

    const GdkRGBA fallback_header = blend(theme.window_bg, theme.selection_bg, 0.45);
    theme.header_bg = color_or(file, "WM", "activeBackground", fallback_header);
    theme.header_fg = color_or(file, "WM", "activeForeground", theme.window_fg);
    theme.header_inactive_bg = color_or(file, "WM", "inactiveBackground", theme.window_bg);
    theme.header_inactive_fg = color_or(file, "WM", "inactiveForeground", theme.inactive_fg);

    if (gchar *font = g_key_file_get_string(file, "General", "font", nullptr)) {
        gchar **parts = g_strsplit(font, ",", 3);
        if (parts[0] && *parts[0]) {
            theme.font_family = parts[0];
            if (parts[1] && *parts[1])
                theme.font_size = std::atoi(parts[1]);
        }
        g_strfreev(parts);
        g_free(font);
    }

    theme.dark = luminance(theme.window_bg) < 0.5;
    theme.valid = true;
    g_object_set(gtk_settings_get_default(), "gtk-application-prefer-dark-theme", theme.dark, nullptr);

    g_key_file_free(file);
    return true;
}

std::string build_css(const ThemePalette *theme)
{
    std::ostringstream css;
    css <<
        ".bgcut-titlebar { min-height: 26px; padding: 0 6px; }\n"
        ".bgcut-titlebar .title { font-weight: 600; margin: 0; }\n"
        ".bgcut-titlebar button { min-height: 20px; padding: 0 5px; margin: 0; }\n"
        ".bgcut-titlebar button.titlebutton { min-height: 20px; min-width: 20px; padding: 0; border-radius: 4px; }\n"
        ".busy-bubble { background: rgba(0, 0, 0, 0.66); border-radius: 999px; padding: 16px; }";

    if (!theme || !theme->valid) {
        css <<
            ".bgcut-titlebar { background-color: @theme_bg_color; color: @theme_fg_color; "
                "border-bottom: 1px solid alpha(currentColor, 0.12); }\n"
            ".bgcut-titlebar .title { color: @theme_fg_color; }\n"
            ".bgcut-titlebar button { background: transparent; border: none; color: @theme_fg_color; }\n"
            ".bgcut-titlebar button:hover { background-color: alpha(currentColor, 0.10); }\n"
            ".preview-surface { background: @theme_base_color; }"
            ".status-bar { border-top: 1px solid alpha(currentColor, 0.10); }";
        return css.str();
    }

    const GdkRGBA header_hover = blend(theme->header_bg, rgba(1, 1, 1), 0.10);
    const GdkRGBA accent_hover = blend(theme->accent, rgba(1, 1, 1), 0.10);
    const std::string border = css_rgba(theme->window_fg, 0.14);

    if (!theme->font_family.empty() && theme->font_size > 0) {
        std::string family = theme->font_family;
        std::string escaped;
        for (char ch : family) {
            if (ch == '"' || ch == '\\')
                escaped += '\\';
            escaped += ch;
        }
        css << "window { font-family: \"" << escaped << "\"; font-size: "
            << theme->font_size << "pt; }\n";
    }

    css <<
        "window, .background { background-color: " << css_color(theme->window_bg)
            << "; color: " << css_color(theme->window_fg) << "; }\n"
        ".bgcut-titlebar { background-color: " << css_color(theme->header_bg)
            << "; color: " << css_color(theme->header_fg)
            << "; border-bottom: 1px solid " << border << "; }\n"
        "window:backdrop .bgcut-titlebar { background-color: " << css_color(theme->header_inactive_bg)
            << "; color: " << css_color(theme->header_inactive_fg) << "; }\n"
        ".bgcut-titlebar .title { color: " << css_color(theme->header_fg) << "; }\n"
        "window:backdrop .bgcut-titlebar .title { color: " << css_color(theme->header_inactive_fg) << "; }\n"
        ".bgcut-titlebar button { background: transparent; border: 1px solid transparent; color: "
            << css_color(theme->header_fg) << "; }\n"
        ".bgcut-titlebar button:hover { background-color: " << css_color(header_hover)
            << "; border-color: " << border << "; }\n"
        ".bgcut-titlebar button.close:hover { background-color: #e81123; border-color: #e81123; color: #ffffff; }\n"
        "window:backdrop .bgcut-titlebar button { color: " << css_color(theme->header_inactive_fg) << "; }\n"
        "button.suggested-action { background-image: none; background-color: " << css_color(theme->accent)
            << "; color: " << css_color(theme->selection_fg)
            << "; border-color: " << css_color(theme->accent) << "; }\n"
        "button.suggested-action:hover { background-color: " << css_color(accent_hover) << "; }\n"
        ".preview-surface { background-color: " << css_color(theme->view_bg) << "; }\n"
        ".status-bar { border-top: 1px solid " << border << "; }\n"
        ".dim-label { color: " << css_color(theme->inactive_fg) << "; }\n"
        "tooltip, tooltip.background { background-color: " << css_color(theme->tooltip_bg)
            << "; color: " << css_color(theme->tooltip_fg) << "; }\n"
        "popover, menu { background-color: " << css_color(theme->window_bg)
            << "; color: " << css_color(theme->window_fg) << "; }\n"
        "selection, *:selected { background-color: " << css_color(theme->selection_bg)
            << "; color: " << css_color(theme->selection_fg) << "; }\n";
    return css.str();
}

void install_css()
{
    static GtkCssProvider *provider = nullptr;
    if (!provider) {
        provider = gtk_css_provider_new();
        gtk_style_context_add_provider_for_screen(gdk_screen_get_default(),
                                                  GTK_STYLE_PROVIDER(provider),
                                                  GTK_STYLE_PROVIDER_PRIORITY_APPLICATION);
    }

    ThemePalette theme;
    load_qt_palette(theme);
    const std::string css = build_css(theme.valid ? &theme : nullptr);
    gtk_css_provider_load_from_data(provider, css.c_str(), -1, nullptr);
}

void build_window()
{
    app.window = gtk_application_window_new(app.application);
    gtk_window_set_title(GTK_WINDOW(app.window), "BgCut");
    gtk_window_set_default_size(GTK_WINDOW(app.window), 860, 620);
    gtk_window_set_icon_name(GTK_WINDOW(app.window), kAppId);
    app.titlebar = build_titlebar();
    gtk_window_set_titlebar(GTK_WINDOW(app.window), app.titlebar);
    g_signal_connect(app.window, "window-state-event", G_CALLBACK(on_window_state_event), nullptr);

    install_css();

    GtkWidget *content = gtk_box_new(GTK_ORIENTATION_VERTICAL, 0);
    gtk_container_add(GTK_CONTAINER(app.window), content);

    GtkWidget *overlay = gtk_overlay_new();
    gtk_box_pack_start(GTK_BOX(content), overlay, TRUE, TRUE, 0);

    app.stack = gtk_stack_new();
    gtk_stack_set_transition_type(GTK_STACK(app.stack), GTK_STACK_TRANSITION_TYPE_CROSSFADE);
    gtk_stack_set_transition_duration(GTK_STACK(app.stack), 160);
    gtk_widget_set_hexpand(app.stack, TRUE);
    gtk_widget_set_vexpand(app.stack, TRUE);
    gtk_stack_add_named(GTK_STACK(app.stack), build_empty_page(), "empty");

    app.drawing = gtk_drawing_area_new();
    gtk_widget_set_hexpand(app.drawing, TRUE);
    gtk_widget_set_vexpand(app.drawing, TRUE);
    GtkStyleContext *drawing_style = gtk_widget_get_style_context(app.drawing);
    gtk_style_context_add_class(drawing_style, "preview-surface");
    g_signal_connect(app.drawing, "draw", G_CALLBACK(on_draw), nullptr);
    gtk_stack_add_named(GTK_STACK(app.stack), app.drawing, "preview");
    gtk_stack_set_visible_child_name(GTK_STACK(app.stack), "empty");
    gtk_overlay_add_overlay(GTK_OVERLAY(overlay), app.stack);

    app.spinner_bubble = gtk_box_new(GTK_ORIENTATION_VERTICAL, 0);
    gtk_widget_set_halign(app.spinner_bubble, GTK_ALIGN_CENTER);
    gtk_widget_set_valign(app.spinner_bubble, GTK_ALIGN_CENTER);
    gtk_style_context_add_class(gtk_widget_get_style_context(app.spinner_bubble), "busy-bubble");
    app.spinner = gtk_spinner_new();
    gtk_widget_set_size_request(app.spinner, 32, 32);
    gtk_box_pack_start(GTK_BOX(app.spinner_bubble), app.spinner, FALSE, FALSE, 0);
    gtk_widget_set_no_show_all(app.spinner_bubble, TRUE);
    gtk_widget_set_visible(app.spinner_bubble, FALSE);
    gtk_overlay_add_overlay(GTK_OVERLAY(overlay), app.spinner_bubble);

    GtkWidget *status_bar = gtk_box_new(GTK_ORIENTATION_HORIZONTAL, 8);
    gtk_style_context_add_class(gtk_widget_get_style_context(status_bar), "status-bar");
    gtk_widget_set_margin_start(status_bar, 14);
    gtk_widget_set_margin_end(status_bar, 14);
    gtk_widget_set_margin_top(status_bar, 8);
    gtk_widget_set_margin_bottom(status_bar, 8);
    app.status = gtk_label_new("Drop an image or press Open.");
    gtk_label_set_xalign(GTK_LABEL(app.status), 0.0f);
    gtk_label_set_ellipsize(GTK_LABEL(app.status), PANGO_ELLIPSIZE_END);
    gtk_box_pack_start(GTK_BOX(status_bar), app.status, TRUE, TRUE, 0);
    GtkWidget *offline = gtk_label_new("offline");
    gtk_style_context_add_class(gtk_widget_get_style_context(offline), "dim-label");
    gtk_box_pack_end(GTK_BOX(status_bar), offline, FALSE, FALSE, 0);
    gtk_box_pack_start(GTK_BOX(content), status_bar, FALSE, FALSE, 0);

    GtkTargetEntry targets[] = {{const_cast<gchar *>("text/uri-list"), 0, 0}};
    gtk_drag_dest_set(app.window, GTK_DEST_DEFAULT_ALL, targets, 1, GDK_ACTION_COPY);
    g_signal_connect(app.window, "drag-data-received", G_CALLBACK(on_drag_data_received), nullptr);

    g_signal_connect(app.window, "destroy", G_CALLBACK(on_window_destroy), nullptr);

    setup_actions();
    gtk_widget_show_all(app.window);
    gtk_widget_set_visible(app.spinner_bubble, FALSE);
}

void ensure_window()
{
    if (!app.window)
        build_window();
}

void on_activate(GtkApplication *application, gpointer)
{
    app.application = application;
    app.model_path = find_model();
    ensure_window();
    gtk_window_present(GTK_WINDOW(app.window));
}

void on_open(GtkApplication *application, GFile **files, gint count, const gchar *, gpointer)
{
    app.application = application;
    if (app.model_path.empty())
        app.model_path = find_model();
    ensure_window();
    gtk_window_present(GTK_WINDOW(app.window));
    if (count > 0) {
        char *path = g_file_get_path(files[0]);
        if (path) {
            open_path(path);
            g_free(path);
        }
    }
}

} // namespace

int main(int argc, char **argv)
{
    GtkApplication *application = gtk_application_new(kAppId, G_APPLICATION_HANDLES_OPEN);
    g_signal_connect(application, "activate", G_CALLBACK(on_activate), nullptr);
    g_signal_connect(application, "open", G_CALLBACK(on_open), nullptr);
    const int status = g_application_run(G_APPLICATION(application), argc, argv);
    g_object_unref(application);
    return status;
}
