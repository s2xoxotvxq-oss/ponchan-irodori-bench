plugins {
    id("com.android.application")
    id("org.jetbrains.kotlin.android")
}

android {
    namespace = "com.ponchan.bench"
    compileSdk = 35

    defaultConfig {
        applicationId = "com.ponchan.bench"
        minSdk = 29
        targetSdk = 35
        versionCode = 1
        versionName = "1.0"
        ndk {
            // POCO F7 is arm64. One ABI keeps the APK small.
            abiFilters += "arm64-v8a"
        }
    }

    buildTypes {
        debug {
            isMinifyEnabled = false
        }
    }
    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }
    kotlinOptions {
        jvmTarget = "17"
    }
}

dependencies {
    // Pinned. The standard Android AAR bundles CPU + XNNPACK + NNAPI EPs.
    // QNN is a separate artifact (onnxruntime-android-qnn) and cannot be
    // combined with this one in a single APK; NNAPI on Snapdragon devices
    // is the route that may reach the vendor NPU driver.
    implementation("com.microsoft.onnxruntime:onnxruntime-android:1.23.2")
}
