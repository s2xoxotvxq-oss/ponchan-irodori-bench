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
        versionCode = 2
        versionName = "1.1-qnn"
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
    packaging {
        jniLibs {
            // QNN HTP needs its DSP skel libraries extracted to disk so
            // ADSP_LIBRARY_PATH can point at them.
            useLegacyPackaging = true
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
    // QNN variant: same ORT version as v1 (1.23.2) but the QNN artifact,
    // which bundles the QNN EP plus the default CPU EP. It cannot coexist
    // with the standard onnxruntime-android artifact in one APK.
    // Its POM pulls com.qualcomm.qti:qnn-runtime (2.37.1 for this version).
    implementation("com.microsoft.onnxruntime:onnxruntime-android-qnn:1.23.2")
}
